"""Módulo de gravação de composição visual do PackMeasure (Issue #7).

Produz arquivos de vídeo contendo uma composição visual gerada pela aplicação
(sem gravação de áudio e sem captura integral da tela do computador), reunindo:
    - Imagem da câmera esquerda (com bounding box quando associada à captura ativa);
    - Imagem da câmera direita correspondente;
    - Identificação das câmeras e resolução;
    - Indicador visível de gravação ativa, tempo decorrido e timestamp;
    - Dimensões estimadas, estado da medição, embalagem recomendada e preço.

Garante proteção contra sobreposição de resultados antigos em frames de uma nova
captura ou preview, negociação real de codecs disponíveis no ambiente (preferência
por MP4 com fallback funcional), nomes únicos em ``data/recordings/``, liberação
adequada no encerramento ou desconexão das câmeras e verificação via ``VideoCapture``.
"""

from __future__ import annotations

import atexit
import logging
import math
import threading
import time
import unicodedata
import weakref
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.capture import StereoPair
from src.measurement import MeasurementQualityStatus
from src.packaging import PackageStatus

if TYPE_CHECKING:
    from src.session import PipelineRunBundle

logger = logging.getLogger(__name__)

RECORDINGS_DIR = Path("data/recordings")
DEFAULT_RECORDING_SIZE: Tuple[int, int] = (1280, 540)
DEFAULT_RECORDING_FPS: float = 5.0

RECORDING_DISCLAIMER = (
    "Este vídeo é uma composição visual gerada pela aplicação PackMeasure com as imagens "
    "das câmeras e os resultados associados (sem áudio). Não é uma gravação integral da tela."
)

# Ordem validada para o ambiente: MP4 (mp4v) primeiro, seguido de fallbacks AVI/MKV.
CODEC_CANDIDATES: Tuple[Tuple[str, str, str], ...] = (
    (".mp4", "mp4v", "MP4 (MPEG-4 / mp4v)"),
    (".avi", "MJPG", "AVI (Motion JPEG / MJPG)"),
    (".avi", "XVID", "AVI (XVID)"),
    (".mkv", "MJPG", "MKV (Motion JPEG / MJPG)"),
)


# ============================================================================
# Utilitários de Texto e Desenho OpenCV (Identidade Slate / Teal)
# ============================================================================


def _ascii_safe(text: str) -> str:
    """Remove acentos para renderização limpa nas fontes bitmap do OpenCV."""
    norm = unicodedata.normalize("NFKD", str(text or ""))
    ascii_txt = norm.encode("ascii", "ignore").decode("ascii")
    return ascii_txt


def _format_duration_mmss(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    mins, rem = divmod(sec, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def _format_ptbr(val: float, decimals: int = 1) -> str:
    return f"{float(val):.{decimals}f}".replace(".", ",")


def _fit_image_into_box(
    image: Optional[np.ndarray],
    box_w: int,
    box_h: int,
    placeholder_text: str = "Sem imagem disponivel",
) -> Tuple[np.ndarray, str]:
    """Redimensiona preservando proporção (letterbox) para um painel fixo BGR."""
    canvas = np.full((box_h, box_w, 3), (9, 14, 23), dtype=np.uint8)
    if image is None or image.size == 0:
        cv2.putText(
            canvas,
            _ascii_safe(placeholder_text),
            (max(16, box_w // 2 - 110), box_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        return canvas, "—"

    bgr = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 2
        else image[:, :, :3].copy()
    )
    ih, iw = bgr.shape[:2]
    res_txt = f"{iw}x{ih}"
    if iw <= 0 or ih <= 0:
        return canvas, "—"

    scale = min(float(box_w) / float(iw), float(box_h) / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0 = (box_w - nw) // 2
    y0 = (box_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas, res_txt


def _generate_unique_recording_path(output_dir: Path, ext: str) -> Path:
    """Gera nome único preservando gravações existentes em ``data/recordings/``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    candidate = output_dir / f"packmeasure_rec_{ts}{ext}"
    idx = 1
    while candidate.exists():
        candidate = output_dir / f"packmeasure_rec_{ts}_{idx:02d}{ext}"
        idx += 1
    return candidate


# ============================================================================
# Modelos de Retorno e Verificação
# ============================================================================


@dataclass
class RecordingStartResult:
    """Resultado da inicialização de uma sessão de gravação."""

    started: bool
    filepath: Optional[Path] = None
    codec_fourcc: Optional[str] = None
    format_label: Optional[str] = None
    used_fallback: bool = False
    error_message: Optional[str] = None


@dataclass
class VideoVerificationResult:
    """Resultado da verificação objetiva de leitura via ``cv2.VideoCapture``."""

    valid: bool
    file_exists: bool
    file_size_bytes: int
    width: int
    height: int
    fps: float
    readable_frames: int
    duration_s: float
    error_message: Optional[str] = None


@dataclass
class RecordingArtifactInfo:
    """Metadados consolidados de uma gravação encerrada."""

    valid: bool
    filepath: Optional[Path]
    filename: str
    format_label: str
    codec_fourcc: str
    width: int
    height: int
    fps: float
    frames_written: int
    verified_readable_frames: int
    duration_s: float
    file_size_bytes: int
    used_fallback: bool
    started_at_iso: str
    ended_at_iso: str
    wall_duration_s: float = 0.0
    disclaimer: str = RECORDING_DISCLAIMER
    error_message: Optional[str] = None


# ============================================================================
# Composição Visual dos Frames Gravados
# ============================================================================


def compose_recording_frame(
    pair: Optional[StereoPair],
    left_label: str = "Camera Esquerda (Ref.)",
    right_label: str = "Camera Direita (Aux.)",
    left_source_id: str = "0",
    right_source_id: str = "2",
    elapsed_s: float = 0.0,
    mode_label: str = "AO VIVO",
    active_capture_id: Optional[str] = None,
    pipeline_run: Optional["PipelineRunBundle"] = None,
    camera_disconnected: bool = False,
    disconnect_reason: Optional[str] = None,
    canvas_size: Tuple[int, int] = DEFAULT_RECORDING_SIZE,
) -> np.ndarray:
    """Compõe um frame BGR consistente com imagens, estado e resultados associados.

    Garantia anti-sobreposição:
        Resultados (OBB, dimensões, estado e embalagem) são renderizados APENAS quando
        ``pipeline_run`` pertence explicitamente a ``active_capture_id`` e ``active_capture_id``
        não é ``None``. Em preview ao vivo ou nova captura ainda não processada, resultados
        antigos nunca são exibidos.
    """
    w_total, h_total = int(canvas_size[0]), int(canvas_size[1])
    canvas = np.full((h_total, w_total, 3), (15, 23, 42), dtype=np.uint8)  # Slate 900 #0F172A

    # Verifica associação estrita captura <-> resultado
    matched_run = (
        pipeline_run
        if (
            pipeline_run is not None
            and active_capture_id is not None
            and pipeline_run.capture_id == active_capture_id
        )
        else None
    )

    # 1. Faixa Superior (48 px)
    cv2.rectangle(canvas, (0, 0), (w_total, 48), (30, 41, 59), -1)  # Slate 800
    cv2.line(canvas, (0, 48), (w_total, 48), (51, 65, 85), 1)

    cv2.putText(
        canvas,
        "PackMeasure | Composicao visual (sem audio)",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (241, 245, 249),
        2,
        cv2.LINE_AA,
    )

    # Badge de modo
    badge_x = 490
    cv2.rectangle(canvas, (badge_x, 11), (badge_x + 175, 37), (22, 32, 50), -1)
    cv2.rectangle(canvas, (badge_x, 11), (badge_x + 175, 37), (166, 184, 20), 1)
    cv2.putText(
        canvas,
        _ascii_safe(mode_label)[:20],
        (badge_x + 10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (212, 182, 45),
        1,
        cv2.LINE_AA,
    )

    # Indicador REC + tempo decorrido + timestamp
    rec_x = w_total - 415
    cv2.circle(canvas, (rec_x, 24), 7, (68, 68, 239), -1, cv2.LINE_AA)
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_str = _format_duration_mmss(elapsed_s)
    cv2.putText(
        canvas,
        f"REC {elapsed_str}  |  {ts_str}",
        (rec_x + 16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )

    # 2. Painéis de Câmera Lado a Lado
    panel_w = 616
    panel_h = 342
    top_y = 66
    left_x = 16
    right_x = w_total - 16 - panel_w

    left_img: Optional[np.ndarray] = None
    right_img: Optional[np.ndarray] = None
    left_tag = f"{left_label} [dev:{left_source_id}]"
    right_tag = f"{right_label} [dev:{right_source_id}]"

    if matched_run is not None:
        if matched_run.left_annotated_original_bgr is not None:
            left_img = matched_run.left_annotated_original_bgr
            left_tag += " + OBB 3D"
        elif matched_run.left_annotated_rectified_bgr is not None:
            left_img = matched_run.left_annotated_rectified_bgr
            left_tag += " + OBB 3D"
        else:
            left_img = matched_run.pair.left
        right_img = matched_run.pair.right
    elif pair is not None:
        left_img = pair.left
        right_img = pair.right

    left_box, res_l = _fit_image_into_box(
        left_img,
        panel_w,
        panel_h,
        placeholder_text="Camera esquerda desconectada" if camera_disconnected else "Aguardando imagem esquerda",
    )
    right_box, res_r = _fit_image_into_box(
        right_img,
        panel_w,
        panel_h,
        placeholder_text="Camera direita desconectada" if camera_disconnected else "Aguardando imagem direita",
    )

    # Bordas e legendas dos painéis
    for px, p_img, tag, res_txt in (
        (left_x, left_box, left_tag, res_l),
        (right_x, right_box, right_tag, res_r),
    ):
        canvas[top_y : top_y + panel_h, px : px + panel_w] = p_img
        cv2.rectangle(canvas, (px, top_y), (px + panel_w, top_y + panel_h), (51, 65, 85), 1)
        # Barra discreta de título dentro do topo do painel
        cv2.rectangle(canvas, (px, top_y - 14), (px + panel_w, top_y), (22, 32, 50), -1)
        cv2.putText(
            canvas,
            _ascii_safe(f"{tag} ({res_txt})"),
            (px + 6, top_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )

    # 3. Rodapé Operacional (118 px: y=418..536)
    foot_y = 418
    cv2.rectangle(canvas, (16, foot_y), (w_total - 16, h_total - 10), (30, 41, 59), -1)
    cv2.rectangle(canvas, (16, foot_y), (w_total - 16, h_total - 10), (51, 65, 85), 1)
    cv2.line(canvas, (430, foot_y + 8), (430, h_total - 18), (51, 65, 85), 1)
    cv2.line(canvas, (855, foot_y + 8), (855, h_total - 18), (51, 65, 85), 1)

    # Determina textos e cores semânticas do rodapé
    state_color_bgr = (148, 163, 184)
    state_title = "AGUARDANDO CAPTURA"
    state_sub = "Preview ativo; nenhuma medicao associada."
    dims_line1 = "C: -- cm | L: -- cm | A: -- cm"
    dims_line2 = "Volume delimitador: --"
    pkg_line1 = "Embalagem: --"
    pkg_line2 = "Preco ref.: --"
    pkg_line3 = ""

    if camera_disconnected:
        state_color_bgr = (68, 68, 239)
        state_title = "CAMERA DESCONECTADA"
        state_sub = _ascii_safe(disconnect_reason or "Gravacao encerrada com seguranca.")[:54]
    elif matched_run is None and _ascii_safe(mode_label).upper().startswith("PROCESS"):
        state_color_bgr = (166, 184, 20)  # Teal
        state_title = "PROCESSANDO CAPTURA"
        state_sub = "Executando pipeline de medicao 3D..."
    elif matched_run is None and pair is not None and _ascii_safe(mode_label).upper() != "AO VIVO":
        state_color_bgr = (248, 189, 56)  # Sky
        state_title = "CAPTURA DISPONIVEL"
        state_sub = "Par carregado; aguardando execucao do pipeline."
    elif matched_run is not None:
        ctx_tags: List[str] = []
        if matched_run.is_synthetic:
            ctx_tags.append("SINTETICO")
        elif matched_run.is_offline_diagnostic:
            ctx_tags.append("OFFLINE")
        ctx_tags.append("nao validado fisicamente")
        ctx_txt = " | ".join(ctx_tags)

        if matched_run.error_message:
            state_color_bgr = (68, 68, 239)
            state_title = "ERRO NO PROCESSAMENTO"
            state_sub = _ascii_safe(matched_run.error_message)[:54]
        elif matched_run.measurement is None:
            state_color_bgr = (148, 163, 184)
            state_title = "PROCESSAMENTO INCOMPLETO"
            state_sub = ctx_txt
        else:
            meas = matched_run.measurement
            q_status = meas.quality_status
            if q_status == MeasurementQualityStatus.BLOCKED or not meas.success or meas.bounding_box is None:
                state_color_bgr = (68, 68, 239)
                state_title = "MEDICAO BLOQUEADA"
                first_reason = meas.blocking_reasons[0] if meas.blocking_reasons else "Pre-requisitos nao atendidos."
                state_sub = _ascii_safe(first_reason)[:54]
                pkg_line1 = "Embalagem: bloqueada"
                pkg_line2 = "Recomendacao suprimida"
            else:
                obb = meas.bounding_box
                dims_line1 = (
                    f"C: {_format_ptbr(obb.length_cm, 1)} cm | "
                    f"L: {_format_ptbr(obb.width_cm, 1)} cm | "
                    f"A: {_format_ptbr(obb.height_cm, 1)} cm"
                )
                dims_line2 = f"Volume OBB: {_format_ptbr(obb.bounding_volume_liters, 2)} L"

                if q_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW:
                    state_color_bgr = (11, 158, 245)  # Amber
                    state_title = "ESTIMADA - REQUER REVISAO"
                    state_sub = ctx_txt
                else:
                    state_color_bgr = (166, 184, 20)  # Teal
                    state_title = "ESTIMADA - SEM ALERTAS CRITICOS"
                    state_sub = ctx_txt

                eff_rec = matched_run.effective_recommendation
                if eff_rec is not None and eff_rec.recommended is not None:
                    best = eff_rec.recommended
                    pkg_name = best.package.name.replace("Caixa de Encomenda ", "Caixa ")
                    pkg_line1 = f"Embalagem: {_ascii_safe(pkg_name)}"
                    pkg_line2 = f"Preco ref.: R$ {_format_ptbr(best.package.price, 2)}"
                    if matched_run.recommendation_is_operator_confirmed:
                        pkg_line3 = "Liberada apos revisao do operador"
                    else:
                        pkg_line3 = f"Ocupacao util: {_format_ptbr(best.occupancy_ratio, 1)}%"
                elif eff_rec is not None and not eff_rec.has_compatible:
                    pkg_line1 = "Sem caixa padrao compativel"
                    pkg_line2 = "Objeto excede limites do catalogo"
                    if matched_run.recommendation_is_operator_confirmed:
                        pkg_line3 = "Consultado apos revisao do operador"
                elif q_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW:
                    pkg_line1 = "Embalagem: suprimida"
                    pkg_line2 = "Aguarda revisao ou nova captura"

    # Coluna 1: Estado da medição
    cv2.putText(canvas, "ESTADO DA MEDICAO", (28, foot_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)
    cv2.putText(canvas, _ascii_safe(state_title), (28, foot_y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, state_color_bgr, 2, cv2.LINE_AA)
    cv2.putText(canvas, _ascii_safe(state_sub), (28, foot_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (203, 213, 225), 1, cv2.LINE_AA)
    cap_txt = f"Captura: {active_capture_id or 'preview'}"
    cv2.putText(canvas, _ascii_safe(cap_txt)[:48], (28, foot_y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (148, 163, 184), 1, cv2.LINE_AA)

    # Coluna 2: Dimensões estimadas
    cv2.putText(canvas, "DIMENSOES ESTIMADAS", (446, foot_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)
    cv2.putText(canvas, _ascii_safe(dims_line1), (446, foot_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (241, 245, 249), 2, cv2.LINE_AA)
    cv2.putText(canvas, _ascii_safe(dims_line2), (446, foot_y + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (56, 189, 248), 1, cv2.LINE_AA)

    # Coluna 3: Embalagem e preço
    cv2.putText(canvas, "RECOMENDACAO DE EMBALAGEM", (870, foot_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)
    cv2.putText(canvas, _ascii_safe(pkg_line1), (870, foot_y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (52, 211, 153) if "Caixa" in pkg_line1 else (241, 245, 249), 2, cv2.LINE_AA)
    cv2.putText(canvas, _ascii_safe(pkg_line2), (870, foot_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (203, 213, 225), 1, cv2.LINE_AA)
    if pkg_line3:
        cv2.putText(canvas, _ascii_safe(pkg_line3), (870, foot_y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (251, 191, 36), 1, cv2.LINE_AA)

    return canvas


# ============================================================================
# Verificação de Arquivo de Vídeo via VideoCapture
# ============================================================================


def verify_video_file(filepath: Path) -> VideoVerificationResult:
    """Reabre o vídeo gravado com ``cv2.VideoCapture`` e valida integridade e métricas."""
    path = Path(filepath)
    if not path.exists():
        return VideoVerificationResult(
            valid=False,
            file_exists=False,
            file_size_bytes=0,
            width=0,
            height=0,
            fps=0.0,
            readable_frames=0,
            duration_s=0.0,
            error_message=f"Arquivo não encontrado: {path}",
        )

    size_bytes = int(path.stat().st_size)
    if size_bytes <= 0:
        return VideoVerificationResult(
            valid=False,
            file_exists=True,
            file_size_bytes=0,
            width=0,
            height=0,
            fps=0.0,
            readable_frames=0,
            duration_s=0.0,
            error_message="Arquivo de vídeo está vazio (0 bytes).",
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return VideoVerificationResult(
            valid=False,
            file_exists=True,
            file_size_bytes=size_bytes,
            width=0,
            height=0,
            fps=0.0,
            readable_frames=0,
            duration_s=0.0,
            error_message="OpenCV VideoCapture não conseguiu abrir o arquivo gravado.",
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        readable = 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        consistent = True
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            fh, fw = frame.shape[:2]
            if width == 0 or height == 0:
                width, height = fw, fh
            elif (fw, fh) != (width, height):
                consistent = False
            readable += 1
    finally:
        cap.release()

    if readable <= 0:
        return VideoVerificationResult(
            valid=False,
            file_exists=True,
            file_size_bytes=size_bytes,
            width=width,
            height=height,
            fps=fps,
            readable_frames=0,
            duration_s=0.0,
            error_message="Nenhum frame legível encontrado no vídeo gravado.",
        )

    if not consistent:
        return VideoVerificationResult(
            valid=False,
            file_exists=True,
            file_size_bytes=size_bytes,
            width=width,
            height=height,
            fps=fps,
            readable_frames=readable,
            duration_s=0.0,
            error_message="Resolução inconsistente entre os frames lidos.",
        )

    eff_fps = fps if fps > 0.0 else DEFAULT_RECORDING_FPS
    duration_s = float(readable) / eff_fps
    return VideoVerificationResult(
        valid=True,
        file_exists=True,
        file_size_bytes=size_bytes,
        width=width,
        height=height,
        fps=eff_fps,
        readable_frames=readable,
        duration_s=duration_s,
    )


# ============================================================================
# Gerenciador da Sessão de Gravação (VideoRecorderSession)
# ============================================================================


class VideoRecorderSession:
    """Controlador robusto de gravação de composição visual com OpenCV ``VideoWriter``."""

    def __init__(
        self,
        output_dir: Path = RECORDINGS_DIR,
        target_fps: float = DEFAULT_RECORDING_FPS,
        frame_size: Tuple[int, int] = DEFAULT_RECORDING_SIZE,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.target_fps = float(max(1.0, target_fps))
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))

        self._lock = threading.RLock()
        self._writer: Optional[cv2.VideoWriter] = None
        self.is_recording: bool = False
        self.filepath: Optional[Path] = None
        self.codec_fourcc: str = ""
        self.format_label: str = ""
        self.used_fallback: bool = False
        self.started_at_monotonic: float = 0.0
        self.started_at_iso: str = ""
        self.last_write_monotonic: float = 0.0
        self.frames_written: int = 0
        self.error_message: Optional[str] = None

        self_ref = weakref.ref(self)

        def _atexit_cleanup() -> None:
            inst = self_ref()
            if inst is not None:
                inst._cleanup_on_exit()

        self._atexit_cb = _atexit_cleanup
        atexit.register(self._atexit_cb)

    def _cleanup_on_exit(self) -> None:
        """Garante liberação do VideoWriter caso o processo termine com gravação aberta."""
        with self._lock:
            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception:
                    pass
                self._writer = None
            self.is_recording = False

    @property
    def elapsed_seconds(self) -> float:
        """Tempo real decorrido em segundos desde o início da gravação ativa."""
        if not self.is_recording or self.started_at_monotonic <= 0.0:
            return 0.0
        return max(0.0, time.monotonic() - self.started_at_monotonic)

    @property
    def estimated_video_duration_s(self) -> float:
        """Duração estimada do vídeo produzido até o momento (frames / FPS)."""
        if self.target_fps <= 0.0:
            return 0.0
        return float(self.frames_written) / self.target_fps

    def start(self) -> RecordingStartResult:
        """Inicia gravação negociando codec real disponível no ambiente."""
        with self._lock:
            if self.is_recording:
                return RecordingStartResult(
                    started=True,
                    filepath=self.filepath,
                    codec_fourcc=self.codec_fourcc,
                    format_label=self.format_label,
                    used_fallback=self.used_fallback,
                )

            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.error_message = None

            tried_errors: List[str] = []
            for idx, (ext, fourcc, label) in enumerate(CODEC_CANDIDATES):
                candidate_path = _generate_unique_recording_path(self.output_dir, ext)
                code = cv2.VideoWriter_fourcc(*fourcc)
                writer = cv2.VideoWriter(str(candidate_path), code, self.target_fps, self.frame_size)
                if writer.isOpened():
                    self._writer = writer
                    self.filepath = candidate_path
                    self.codec_fourcc = fourcc
                    self.format_label = label
                    self.used_fallback = idx > 0
                    self.is_recording = True
                    self.started_at_monotonic = time.monotonic()
                    self.last_write_monotonic = 0.0
                    self.started_at_iso = datetime.now().astimezone().isoformat()
                    self.frames_written = 0
                    logger.info(
                        "Gravação iniciada: %s (codec=%s, fps=%.1f, size=%s, fallback=%s)",
                        candidate_path,
                        fourcc,
                        self.target_fps,
                        self.frame_size,
                        self.used_fallback,
                    )
                    return RecordingStartResult(
                        started=True,
                        filepath=candidate_path,
                        codec_fourcc=fourcc,
                        format_label=label,
                        used_fallback=self.used_fallback,
                    )

                writer.release()
                if candidate_path.exists():
                    try:
                        candidate_path.unlink()
                    except Exception:
                        pass
                tried_errors.append(f"{label} indisponível")

            self.error_message = "Nenhum codec compatível pôde ser inicializado: " + " ; ".join(tried_errors)
            return RecordingStartResult(started=False, error_message=self.error_message)

    def _prepare_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Normaliza tipo, canais e resolução do frame antes de gravar."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Frame vazio não pode ser gravado.")
        img = (
            cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
            if frame_bgr.ndim == 2
            else frame_bgr[:, :, :3]
        )
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        tw, th = self.frame_size
        if (img.shape[1], img.shape[0]) != (tw, th):
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        pace_realtime: bool = False,
        max_dup_frames: int = 15,
        force: bool = True,
    ) -> int:
        """Escreve frame na gravação ativa preservando resolução consistente e ritmo temporal."""
        with self._lock:
            if not self.is_recording or self._writer is None:
                return 0

            now = time.monotonic()
            if pace_realtime and self.started_at_monotonic > 0.0:
                elapsed = max(0.0, now - self.started_at_monotonic)
                target_frames = max(1, int(math.floor(elapsed * self.target_fps)) + 1)
                deficit = target_frames - self.frames_written
                if deficit <= 0:
                    if not force:
                        return 0
                    repeats = 1
                else:
                    repeats = min(int(max_dup_frames), deficit)
            else:
                repeats = 1

            prepared = self._prepare_frame(frame_bgr)
            for _ in range(repeats):
                self._writer.write(prepared)
                self.frames_written += 1

            self.last_write_monotonic = now
            return repeats

    def handle_camera_disconnect(self, reason: str = "Câmeras desconectadas durante a gravação.") -> Optional[RecordingArtifactInfo]:
        """Registra frame informativo de desconexão e fecha o vídeo com segurança."""
        with self._lock:
            if not self.is_recording:
                return None
            try:
                disc_frame = compose_recording_frame(
                    pair=None,
                    elapsed_s=self.elapsed_seconds,
                    mode_label="DESCONECTADA",
                    camera_disconnected=True,
                    disconnect_reason=reason,
                    canvas_size=self.frame_size,
                )
                self.write_frame(disc_frame, pace_realtime=False)
            except Exception as exc:
                logger.warning("Falha ao escrever frame de desconexão: %s", exc)
            return self.stop()

    def stop(self) -> RecordingArtifactInfo:
        """Encerra gravação, libera arquivo, remove vazios e valida reprodução."""
        with self._lock:
            ended_iso = datetime.now().astimezone().isoformat()
            wall_elapsed = self.elapsed_seconds
            target_path = self.filepath
            written = int(self.frames_written)
            codec = self.codec_fourcc
            fmt = self.format_label
            used_fb = self.used_fallback
            started_iso = self.started_at_iso

            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception as exc:
                    logger.warning("Erro ao liberar VideoWriter: %s", exc)
                self._writer = None

            self.is_recording = False

            if target_path is None:
                return RecordingArtifactInfo(
                    valid=False,
                    filepath=None,
                    filename="",
                    format_label=fmt,
                    codec_fourcc=codec,
                    width=self.frame_size[0],
                    height=self.frame_size[1],
                    fps=self.target_fps,
                    frames_written=0,
                    verified_readable_frames=0,
                    duration_s=0.0,
                    wall_duration_s=wall_elapsed,
                    file_size_bytes=0,
                    used_fallback=used_fb,
                    started_at_iso=started_iso,
                    ended_at_iso=ended_iso,
                    error_message="Nenhum arquivo de gravação foi inicializado.",
                )

            if written <= 0:
                if target_path.exists():
                    try:
                        target_path.unlink()
                    except Exception:
                        pass
                return RecordingArtifactInfo(
                    valid=False,
                    filepath=None,
                    filename=target_path.name,
                    format_label=fmt,
                    codec_fourcc=codec,
                    width=self.frame_size[0],
                    height=self.frame_size[1],
                    fps=self.target_fps,
                    frames_written=0,
                    verified_readable_frames=0,
                    duration_s=0.0,
                    wall_duration_s=wall_elapsed,
                    file_size_bytes=0,
                    used_fallback=used_fb,
                    started_at_iso=started_iso,
                    ended_at_iso=ended_iso,
                    error_message="Gravação encerrada sem frames válidos; arquivo vazio evitado.",
                )

            ver = verify_video_file(target_path)
            return RecordingArtifactInfo(
                valid=ver.valid,
                filepath=target_path,
                filename=target_path.name,
                format_label=fmt,
                codec_fourcc=codec,
                width=ver.width or self.frame_size[0],
                height=ver.height or self.frame_size[1],
                fps=ver.fps or self.target_fps,
                frames_written=written,
                verified_readable_frames=ver.readable_frames,
                duration_s=ver.duration_s,
                wall_duration_s=wall_elapsed,
                file_size_bytes=ver.file_size_bytes,
                used_fallback=used_fb,
                started_at_iso=started_iso,
                ended_at_iso=ended_iso,
                error_message=ver.error_message,
            )
