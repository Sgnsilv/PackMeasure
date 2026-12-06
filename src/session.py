"""Gerenciamento de sessão física, orquestração do pipeline e confirmação do operador (Issue #7).

Reutiliza integralmente os módulos consolidados das Issues #1 a #6:
    - ``src.calibration`` (``StereoCalibrationResult``, ``list_saved_calibration_pairs``)
    - ``src.rectification`` (``StereoRectifier``, ``RectificationConfig``)
    - ``src.disparity`` (``SGBMConfig``, ``compute_disparity``, ``estimate_disparity_range``)
    - ``src.depth`` (``DepthConfig``, ``estimate_depth``)
    - ``src.plane`` (``compute_calibration_fingerprint``, ``validate_plane_reference_compatibility``,
      ``invalidate_plane_reference``, ``load_plane_reference``, ``PersistedPlaneReference``)
    - ``src.reconstruction`` (``ReconstructionConfig``, ``run_reconstruction_pipeline``)
    - ``src.measurement`` (``MeasurementConfig``, ``MeasurementQualityStatus``, ``PackagingParams``,
      ``measure_object_from_reconstruction``, ``recommend_packaging_for_obb``,
      ``project_bounding_box_to_original_left``, ``project_bounding_box_to_rectified_left``,
      ``render_bounding_box_projection``)
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.calibration import StereoCalibrationResult
from src.capture import StereoPair
from src.depth import DepthConfig, DepthResult, estimate_depth
from src.disparity import (
    DisparityRangeEstimate,
    DisparityResult,
    SGBMConfig,
    compute_disparity,
    estimate_disparity_range,
)
from src.measurement import (
    BoundingBoxProjectionResult,
    MeasurementConfig,
    MeasurementQualityStatus,
    MeasurementResult,
    PackagingParams,
    measure_object_from_reconstruction,
    project_bounding_box_to_original_left,
    project_bounding_box_to_rectified_left,
    recommend_packaging_for_obb,
    render_bounding_box_projection,
)
from src.packaging import (
    DEFAULT_MARGIN_PER_FACE,
    DEFAULT_MIN_OCCUPANCY_THRESHOLD,
    DEFAULT_WALL_THICKNESS,
    PackageRecommender,
    RecommendationResult,
)
from src.plane import (
    PLANE_REFERENCE_DEFAULT_PATH,
    PersistedPlaneReference,
    PlaneCompatibilityResult,
    compute_calibration_fingerprint,
    invalidate_plane_reference,
    load_plane_reference,
    validate_plane_reference_compatibility,
)
from src.reconstruction import (
    ReconstructionConfig,
    ReconstructionResult,
    run_reconstruction_pipeline,
)
from src.rectification import (
    RectificationConfig,
    RectificationMaps,
    RectificationResult,
    StereoRectifier,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Constantes de Calibração e Sessão Física
# ============================================================================

CALIBRATION_DIR = Path("data/calibration")
CAPTURES_DIR = Path("data/captures")
CALIB_PAIRS_DIR = Path("data/calibration/pairs")
CALIBRATION_STATUS_REGISTRY_PATH = Path("data/calibration/calibration_status.json")

CALIBRATION_STATUS_PROVISIONAL = "provisoria"
CALIBRATION_STATUS_DEFINITIVE = "definitiva"
CALIBRATION_STATUS_UNKNOWN = "desconhecida"

CALIBRATION_STATUS_LABELS: Dict[str, str] = {
    CALIBRATION_STATUS_PROVISIONAL: "Provisória",
    CALIBRATION_STATUS_DEFINITIVE: "Definitiva",
    CALIBRATION_STATUS_UNKNOWN: "Não classificada",
}

DEFAULT_OPERATOR_CONFIRMATION_DISCLAIMER = (
    "Sugestão de embalagem liberada explicitamente após revisão do operador sobre "
    "medição classificada como 'requer revisão'. A confirmação do operador NÃO valida "
    "fisicamente a precisão dimensional (a validação física definitiva depende de validação experimental)."
)


class InvalidationScope(str, Enum):
    """Escopos diferenciados de invalidação na sessão física."""

    RELATIVE_CAMERA_GEOMETRY = "relative_camera_geometry"
    RIG_MOVED_ON_TABLE = "rig_moved_on_table"
    BACKGROUND_OR_LIGHTING = "background_or_lighting"
    CALIBRATION_CHANGED = "calibration_changed"
    NEW_CAPTURE_OR_OBJECT = "new_capture_or_object"


# ============================================================================
# Utilitários de Tempo, IDs e Classificação de Calibração
# ============================================================================


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def generate_setup_id(prefix: str = "sessao") -> str:
    """Gera identificador único legível para a configuração física atual."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:4]
    clean_prefix = (prefix or "sessao").strip().replace(" ", "_")
    return f"{clean_prefix}_{ts}_{suffix}"


def generate_capture_id(prefix: str = "cap") -> str:
    """Gera identificador único para uma captura ou carregamento de par."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    suffix = uuid.uuid4().hex[:4]
    return f"{prefix}_{ts}_{suffix}"


def generate_measurement_id(prefix: str = "meas") -> str:
    """Gera identificador único de medição para rastreabilidade e exportação."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{suffix}"


def list_calibration_files(calib_dir: Path = CALIBRATION_DIR) -> List[Path]:
    """Lista arquivos ``.npz`` de calibração (exclui legado pickle por padrão)."""
    if not calib_dir.exists():
        return []
    files = [
        p
        for p in sorted(calib_dir.glob("*.npz"))
        if "legacy" not in p.name.lower()
    ]
    files.sort(key=lambda p: (0 if p.name == "stereo_calibration.npz" else 1, p.name))
    return files


def load_calibration_status_registry(
    registry_path: Path = CALIBRATION_STATUS_REGISTRY_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Carrega metadados locais de classificação das calibrações (sem alterar ``.npz``)."""
    if not registry_path.exists():
        return {}
    try:
        with registry_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            items = payload.get("calibrations", payload)
            return items if isinstance(items, dict) else {}
    except Exception as exc:
        logger.warning("Falha ao ler registro de calibração %s: %s", registry_path, exc)
    return {}


def set_calibration_classification(
    calib_filename: str,
    status: str,
    note: str = "",
    registry_path: Path = CALIBRATION_STATUS_REGISTRY_PATH,
) -> Path:
    """Persiste classificação provisória/definitiva em JSON local sem modificar o ``.npz``."""
    if status not in (
        CALIBRATION_STATUS_PROVISIONAL,
        CALIBRATION_STATUS_DEFINITIVE,
        CALIBRATION_STATUS_UNKNOWN,
    ):
        raise ValueError(f"Status de calibração inválido: {status!r}.")

    registry = load_calibration_status_registry(registry_path)
    registry[str(calib_filename)] = {
        "status": status,
        "note": str(note or "").strip(),
        "updated_at": _now_iso(),
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "schema_version": "1.0",
                "calibrations": registry,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    return registry_path


def get_calibration_classification(
    calib_path: Optional[Path],
    registry_path: Path = CALIBRATION_STATUS_REGISTRY_PATH,
) -> str:
    """Retorna se a calibração é provisória, definitiva ou não classificada."""
    if calib_path is None:
        return CALIBRATION_STATUS_UNKNOWN
    name = calib_path.name
    registry = load_calibration_status_registry(registry_path)
    entry = registry.get(name)
    if isinstance(entry, dict) and entry.get("status") in CALIBRATION_STATUS_LABELS:
        return str(entry["status"])

    lower = name.lower()
    if lower == "stereo_calibration.npz" or lower.startswith("experiment_"):
        return CALIBRATION_STATUS_PROVISIONAL
    return CALIBRATION_STATUS_UNKNOWN


def get_calibration_classification_label(status: str) -> str:
    """Retorna rótulo legível em português para o status da calibração."""
    return CALIBRATION_STATUS_LABELS.get(status, "Não classificada")


# ============================================================================
# Modelos da Sessão Física e Prontidão Operacional
# ============================================================================


@dataclass
class SessionReadiness:
    """Estado de preparação da sessão física para medição."""

    cameras_or_source_ready: bool
    calibration_ready: bool
    calibration_resolution_match: bool
    background_required: bool
    background_ready: bool
    plane_required: bool
    plane_ready: bool
    ready_for_measurement: bool
    status_code: str
    status_label: str
    warnings: List[str] = field(default_factory=list)
    blocking_items: List[str] = field(default_factory=list)


@dataclass
class PhysicalSessionState:
    """Estado explícito e rastreável da sessão física atual de medição."""

    setup_id: str = field(default_factory=generate_setup_id)
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)

    left_camera_source: str = "0"
    right_camera_source: str = "2"
    resolution: Tuple[int, int] = (1280, 720)

    calibration_path: Optional[str] = None
    calibration_name: Optional[str] = None
    calibration_status: str = CALIBRATION_STATUS_UNKNOWN
    calibration_fingerprint: Optional[str] = None
    calibration_image_size: Optional[Tuple[int, int]] = None
    rectification_cache_key: Optional[str] = None

    background_pair: Optional[StereoPair] = None
    background_pair_id: Optional[str] = None
    background_captured_at: Optional[str] = None
    background_setup_id: Optional[str] = None
    background_calibration_fingerprint: Optional[str] = None
    background_is_offline: bool = False

    plane_reference_path: str = str(PLANE_REFERENCE_DEFAULT_PATH)
    plane_reference: Optional[PersistedPlaneReference] = None
    plane_reference_captured_at: Optional[str] = None
    plane_board_thickness_mm: float = 0.0
    plane_confirmed_on_table: bool = False
    plane_compatibility: Optional[PlaneCompatibilityResult] = None

    requires_recalibration: bool = False
    physical_immobility_verified: bool = False  # Metadados NUNCA comprovam imobilidade física
    invalidation_history: List[Dict[str, Any]] = field(default_factory=list)

    def _touch(self) -> None:
        self.updated_at = _now_iso()
        self.physical_immobility_verified = False

    def _record_invalidation(self, scope: InvalidationScope, reason: str, actions: List[str]) -> None:
        self.invalidation_history.append(
            {
                "timestamp": _now_iso(),
                "scope": scope.value,
                "reason": reason,
                "actions": list(actions),
                "setup_id": self.setup_id,
            }
        )
        if len(self.invalidation_history) > 30:
            self.invalidation_history = self.invalidation_history[-30:]

    def clear_background(self) -> bool:
        """Limpa a captura de referência do fundo atual."""
        had_bg = self.background_pair is not None or self.background_pair_id is not None
        self.background_pair = None
        self.background_pair_id = None
        self.background_captured_at = None
        self.background_setup_id = None
        self.background_calibration_fingerprint = None
        self.background_is_offline = False
        self._touch()
        return had_bg

    def clear_plane_reference_memory(self) -> bool:
        """Limpa a referência de plano carregada em memória."""
        had_ref = self.plane_reference is not None or self.plane_compatibility is not None
        self.plane_reference = None
        self.plane_reference_captured_at = None
        self.plane_confirmed_on_table = False
        self.plane_compatibility = None
        self._touch()
        return had_ref

    def refresh_plane_compatibility(
        self,
        calibration: Optional[StereoCalibrationResult],
        maps: Optional[RectificationMaps] = None,
    ) -> Optional[PlaneCompatibilityResult]:
        """Reavalia compatibilidade por metadados da referência de plano salva."""
        ref_path = Path(self.plane_reference_path)
        ref = self.plane_reference
        if ref is None and ref_path.exists():
            try:
                ref = load_plane_reference(ref_path)
                self.plane_reference = ref
                self.plane_reference_captured_at = ref.metadata.created_at
                self.plane_board_thickness_mm = float(ref.metadata.board_thickness_m * 1000.0)
                self.plane_confirmed_on_table = bool(ref.metadata.confirmed_resting_on_table)
            except Exception as exc:
                logger.warning("Falha ao carregar referência de plano %s: %s", ref_path, exc)
                self.plane_reference = None
                self.plane_compatibility = None
                return None

        if ref is None or calibration is None:
            self.plane_compatibility = None
            return None

        eff_maps = maps
        if eff_maps is None:
            try:
                eff_maps, _ = StereoRectifier().get_maps(calibration, RectificationConfig())
            except Exception as exc:
                logger.warning("Não foi possível calcular mapas para validar plano: %s", exc)
                self.plane_compatibility = None
                return None

        compat = validate_plane_reference_compatibility(
            reference=ref,
            calibration=calibration,
            maps=eff_maps,
            expected_setup_id=self.setup_id,
            strict_rectification=False,
        )
        self.plane_compatibility = compat
        self._touch()
        return compat

    def apply_calibration(
        self,
        calibration: StereoCalibrationResult,
        calib_path: Path,
        maps: Optional[RectificationMaps] = None,
        registry_path: Path = CALIBRATION_STATUS_REGISTRY_PATH,
    ) -> List[str]:
        """Associa calibração à sessão e invalida referências geométricas incompatíveis."""
        actions: List[str] = []
        new_fp = compute_calibration_fingerprint(calibration)
        new_size = (int(calibration.image_size[0]), int(calibration.image_size[1]))
        prev_fp = self.calibration_fingerprint

        self.calibration_path = str(calib_path)
        self.calibration_name = calib_path.name
        self.calibration_status = get_calibration_classification(calib_path, registry_path=registry_path)
        self.calibration_fingerprint = new_fp
        self.calibration_image_size = new_size
        self.requires_recalibration = False

        if maps is None:
            try:
                maps, _ = StereoRectifier().get_maps(calibration, RectificationConfig())
            except Exception:
                maps = None
        self.rectification_cache_key = maps.cache_key if maps is not None else None

        if prev_fp is not None and prev_fp != new_fp:
            actions.append(
                f"Calibração alterada para '{calib_path.name}' (fingerprint {new_fp[:12]})."
            )
            if (
                self.background_pair is not None
                and self.background_calibration_fingerprint is not None
                and self.background_calibration_fingerprint != new_fp
            ):
                self.clear_background()
                actions.append("Captura de fundo anterior invalidada por incompatibilidade com a nova calibração.")

            compat = self.refresh_plane_compatibility(calibration, maps=maps)
            if compat is not None and not compat.compatible:
                actions.append("Referência de plano de apoio anterior marcada como incompatível com a nova calibração.")
            self._record_invalidation(
                InvalidationScope.CALIBRATION_CHANGED,
                f"Troca de calibração para '{calib_path.name}'.",
                actions,
            )
        else:
            self.refresh_plane_compatibility(calibration, maps=maps)

        self._touch()
        return actions

    def update_camera_configuration(
        self,
        left_src: str,
        right_src: str,
        resolution: Tuple[int, int],
    ) -> List[str]:
        """Atualiza dispositivos e resolução, invalidando dados incompatíveis quando a resolução muda."""
        actions: List[str] = []
        norm_left = str(left_src).strip()
        norm_right = str(right_src).strip()
        new_res = (int(resolution[0]), int(resolution[1]))

        res_changed = new_res != self.resolution
        cams_changed = (norm_left != self.left_camera_source) or (norm_right != self.right_camera_source)

        self.left_camera_source = norm_left
        self.right_camera_source = norm_right
        self.resolution = new_res

        if res_changed:
            actions.append(
                f"Resolução alterada para {new_res[0]}x{new_res[1]}."
            )
            if self.background_pair is not None:
                bg_h, bg_w = self.background_pair.left.shape[:2]
                if (bg_w, bg_h) != new_res:
                    self.clear_background()
                    actions.append("Fundo capturado em outra resolução foi invalidado.")
            if (
                self.calibration_image_size is not None
                and self.calibration_image_size != new_res
            ):
                actions.append(
                    f"Resolução atual ({new_res[0]}x{new_res[1]}) diverge da calibração ativa "
                    f"({self.calibration_image_size[0]}x{self.calibration_image_size[1]})."
                )
            self._record_invalidation(
                InvalidationScope.RELATIVE_CAMERA_GEOMETRY,
                f"Alteração de resolução para {new_res[0]}x{new_res[1]}.",
                actions,
            )
        elif cams_changed:
            actions.append(
                f"Dispositivos de câmera alterados (Esq={norm_left}, Dir={norm_right}); "
                "verifique se a geometria física permanece compatível com a calibração."
            )

        self._touch()
        return actions

    def invalidate(
        self,
        scope: InvalidationScope,
        reason: str = "",
        invalidate_disk_plane: bool = True,
    ) -> str:
        """Executa invalidação diferenciada conforme a natureza da alteração física."""
        actions: List[str] = []
        clean_reason = reason.strip() or f"Invalidação manual ({scope.value})."

        if scope == InvalidationScope.NEW_CAPTURE_OR_OBJECT:
            actions.append("Resultados da captura anterior limpos; calibração, plano de apoio e fundo preservados.")
        elif scope == InvalidationScope.BACKGROUND_OR_LIGHTING:
            if self.clear_background():
                actions.append("Captura de referência do fundo invalidada.")
            else:
                actions.append("Nenhuma captura de fundo ativa para limpar.")
            actions.append("Calibração estéreo e plano de apoio preservados.")
        elif scope == InvalidationScope.RIG_MOVED_ON_TABLE:
            old_sid = self.setup_id
            self.setup_id = generate_setup_id()
            actions.append(f"Sessão física rotacionada: '{old_sid}' -> '{self.setup_id}'.")
            if self.clear_background():
                actions.append("Captura de fundo invalidada devido à movimentação em relação à mesa.")
            ref_path = Path(self.plane_reference_path)
            if invalidate_disk_plane and ref_path.exists():
                try:
                    invalidate_plane_reference(ref_path, reason=clean_reason)
                    actions.append(f"Referência de plano '{ref_path}' marcada como invalidada no disco.")
                except Exception as exc:
                    actions.append(f"Aviso ao invalidar arquivo de plano: {exc}")
            self.clear_plane_reference_memory()
            actions.append("Calibração estéreo preservada (geometria interna entre câmeras mantida).")
        elif scope == InvalidationScope.RELATIVE_CAMERA_GEOMETRY:
            old_sid = self.setup_id
            self.setup_id = generate_setup_id()
            self.requires_recalibration = True
            actions.append(f"Sessão física rotacionada: '{old_sid}' -> '{self.setup_id}'.")
            actions.append("Sessão marcada como dependente de recalibração estéreo.")
            if self.clear_background():
                actions.append("Captura de fundo invalidada.")
            ref_path = Path(self.plane_reference_path)
            if invalidate_disk_plane and ref_path.exists():
                try:
                    invalidate_plane_reference(ref_path, reason=clean_reason)
                    actions.append(f"Referência de plano '{ref_path}' invalidada no disco.")
                except Exception as exc:
                    actions.append(f"Aviso ao invalidar arquivo de plano: {exc}")
            self.clear_plane_reference_memory()
        elif scope == InvalidationScope.CALIBRATION_CHANGED:
            if self.clear_background():
                actions.append("Captura de fundo anterior limpa após troca de calibração.")
            self.clear_plane_reference_memory()
            actions.append("Referências geométricas dependentes da calibração anterior invalidadas.")

        self._record_invalidation(scope, clean_reason, actions)
        self._touch()
        return " ".join(actions)

    def register_background_capture(
        self,
        pair: StereoPair,
        pair_id: str,
        is_offline: bool = False,
        setup_id_override: Optional[str] = None,
        calib_fp_override: Optional[str] = None,
    ) -> None:
        """Registra o par de cenário vazio (fundo) associado à sessão."""
        self.background_pair = pair
        self.background_pair_id = str(pair_id)
        self.background_captured_at = _now_iso()
        self.background_is_offline = bool(is_offline)
        if is_offline:
            self.background_setup_id = setup_id_override
            self.background_calibration_fingerprint = calib_fp_override
        else:
            self.background_setup_id = setup_id_override if setup_id_override is not None else self.setup_id
            self.background_calibration_fingerprint = (
                calib_fp_override if calib_fp_override is not None else self.calibration_fingerprint
            )
        self._touch()

    def register_plane_reference(
        self,
        ref: PersistedPlaneReference,
        board_thickness_mm: float,
        filepath: Path = PLANE_REFERENCE_DEFAULT_PATH,
        compat: Optional[PlaneCompatibilityResult] = None,
    ) -> None:
        """Registra uma referência física de plano salva na sessão."""
        self.plane_reference_path = str(filepath)
        self.plane_reference = ref
        self.plane_reference_captured_at = ref.metadata.created_at
        self.plane_board_thickness_mm = float(board_thickness_mm)
        self.plane_confirmed_on_table = bool(ref.metadata.confirmed_resting_on_table)
        self.plane_compatibility = compat
        self._touch()

    def evaluate_readiness(
        self,
        segmentation_strategy: str,
        plane_method: str,
        has_live_cameras: bool,
        has_loaded_pair: bool,
        use_bg_for_ransac: bool = False,
    ) -> SessionReadiness:
        """Avalia o estado de preparação da sessão para captura e medição."""
        warnings: List[str] = []
        blocking: List[str] = []

        cameras_or_source_ready = bool(has_live_cameras or has_loaded_pair)
        if not cameras_or_source_ready:
            blocking.append("Conecte o par de câmeras estéreo ou carregue um par offline na Etapa 1.")

        calib_ready = self.calibration_fingerprint is not None and not self.requires_recalibration
        if self.requires_recalibration:
            blocking.append(
                "Alteração na geometria relativa das câmeras informada: realize uma nova calibração ou recarregue calibração compatível."
            )
        elif self.calibration_fingerprint is None:
            blocking.append("Nenhuma calibração estéreo ativa carregada.")

        res_match = True
        if self.calibration_image_size is not None and self.calibration_image_size != self.resolution:
            res_match = False
            blocking.append(
                f"Resolução configurada ({self.resolution[0]}x{self.resolution[1]}) difere da calibração ativa "
                f"({self.calibration_image_size[0]}x{self.calibration_image_size[1]})."
            )

        if self.calibration_status == CALIBRATION_STATUS_PROVISIONAL:
            warnings.append(
                "Calibração ativa classificada como PROVISÓRIA (precisão física definitiva pendente de validação experimental)."
            )

        bg_required = (segmentation_strategy == "background_subtraction") or (
            plane_method == "ransac" and use_bg_for_ransac
        )
        bg_ready = self.background_pair is not None
        if bg_required and not bg_ready:
            blocking.append(
                "A estratégia selecionada exige captura prévia do fundo vazio sem o objeto na Etapa 2."
            )

        plane_required = plane_method in ("saved_reference", "chessboard")
        if plane_method == "saved_reference":
            plane_ready = bool(
                self.plane_reference is not None
                and not self.plane_reference.metadata.invalidated
                and self.plane_compatibility is not None
                and self.plane_compatibility.compatible
            )
            if not plane_ready:
                if self.plane_reference is None:
                    blocking.append(
                        "Plano de apoio ainda não foi estimado e salvo nesta sessão (Etapa 2)."
                    )
                elif self.plane_reference.metadata.invalidated:
                    blocking.append(
                        "A referência de plano de apoio salva foi invalidada; estime e salve novamente na Etapa 2."
                    )
                else:
                    reasons = (
                        self.plane_compatibility.reasons
                        if self.plane_compatibility is not None
                        else ["incompatibilidade com a sessão/calibração ativa"]
                    )
                    blocking.append("Referência de plano incompatível: " + " ; ".join(reasons))
        elif plane_method == "chessboard":
            plane_ready = False
            warnings.append(
                "Plano será estimado diretamente do par de tabuleiro informado na Etapa 2."
            )
        elif plane_method == "ransac":
            plane_ready = True
            warnings.append(
                "Plano será estimado via RANSAC 3D sobre a cena (requer área visível suficiente da mesa)."
            )
        else:
            plane_ready = False
            blocking.append("Método 'Sem plano' não permite estimativa de altura/bounding box apoiada na mesa.")

        ready = (
            cameras_or_source_ready
            and calib_ready
            and res_match
            and (not bg_required or bg_ready)
            and (not plane_required or plane_ready)
        )

        if self.requires_recalibration:
            code = "requer_recalibracao"
            label = "Recalibração necessária"
        elif ready:
            code = "pronta"
            label = "Sessão pronta para medir"
        elif calib_ready and res_match:
            code = "parcial"
            label = "Preparação pendente"
        else:
            code = "incompleta"
            label = "Configuração incompleta"

        return SessionReadiness(
            cameras_or_source_ready=cameras_or_source_ready,
            calibration_ready=calib_ready,
            calibration_resolution_match=res_match,
            background_required=bg_required,
            background_ready=bg_ready,
            plane_required=plane_required,
            plane_ready=plane_ready,
            ready_for_measurement=ready,
            status_code=code,
            status_label=label,
            warnings=warnings,
            blocking_items=blocking,
        )

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Serializa metadados da sessão para exibição técnica e exportação JSON."""
        plane_meta = self.plane_reference.metadata if self.plane_reference is not None else None
        return {
            "setup_id": self.setup_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "left_camera_source": self.left_camera_source,
            "right_camera_source": self.right_camera_source,
            "resolution_px": [int(self.resolution[0]), int(self.resolution[1])],
            "calibration": {
                "path": self.calibration_path,
                "name": self.calibration_name,
                "classification": self.calibration_status,
                "classification_label": get_calibration_classification_label(self.calibration_status),
                "fingerprint": self.calibration_fingerprint,
                "image_size_px": list(self.calibration_image_size) if self.calibration_image_size else None,
                "rectification_cache_key": self.rectification_cache_key,
            },
            "background": {
                "available": self.background_pair is not None,
                "pair_id": self.background_pair_id,
                "captured_at": self.background_captured_at,
                "setup_id": self.background_setup_id,
                "calibration_fingerprint": self.background_calibration_fingerprint,
                "is_offline": self.background_is_offline,
            },
            "support_plane_reference": {
                "path": self.plane_reference_path,
                "available": self.plane_reference is not None,
                "captured_at": self.plane_reference_captured_at,
                "board_thickness_mm": float(self.plane_board_thickness_mm),
                "confirmed_resting_on_table": bool(self.plane_confirmed_on_table),
                "invalidated": bool(plane_meta.invalidated) if plane_meta is not None else None,
                "setup_id": plane_meta.setup_id if plane_meta is not None else None,
                "source_pair_id": plane_meta.source_pair_id if plane_meta is not None else None,
                "compatibility_status": (
                    self.plane_compatibility.status if self.plane_compatibility is not None else None
                ),
                "compatible": (
                    self.plane_compatibility.compatible if self.plane_compatibility is not None else None
                ),
            },
            "requires_recalibration": bool(self.requires_recalibration),
            "physical_immobility_verified": False,
            "invalidation_history": list(self.invalidation_history[-10:]),
        }


def get_plane_reference_ui_state(session: PhysicalSessionState) -> Dict[str, str]:
    """Retorna o estado visual e semântico da referência do plano de apoio (4 estados).

    Diferencia explicitamente:
        - ``invalidada`` (vermelho)
        - ``pendente`` (amarelo)
        - ``compativel`` (verde)
        - ``incompativel`` (vermelho)
    """
    ref = session.plane_reference
    if ref is not None:
        if ref.metadata.invalidated:
            reason = (ref.metadata.invalidation_reason or "").strip()
            return {
                "code": "invalidada",
                "label": "Invalidada",
                "subtext": reason if reason else "referência invalidada; reestime o plano",
                "tone": "blocked",
                "color": "#EF4444",
            }
        compat = session.plane_compatibility
        if compat is not None and compat.compatible:
            return {
                "code": "compativel",
                "label": "Compatível",
                "subtext": "alinhada à sessão e calibração ativa",
                "tone": "done",
                "color": "#10B981",
            }
        reason = (
            compat.reasons[0]
            if (compat is not None and compat.reasons)
            else "diverge da sessão ou calibração ativa"
        )
        return {
            "code": "incompativel",
            "label": "Incompatível",
            "subtext": reason,
            "tone": "blocked",
            "color": "#EF4444",
        }

    # Consulta somente-leitura no disco para diferenciar referência invalidada de pendente
    ref_path = Path(session.plane_reference_path)
    if ref_path.exists():
        try:
            with ref_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            meta = payload.get("metadata", {}) if isinstance(payload, dict) else {}
            if isinstance(meta, dict) and bool(meta.get("invalidated", False)):
                reason = str(meta.get("invalidation_reason") or "").strip()
                return {
                    "code": "invalidada",
                    "label": "Invalidada",
                    "subtext": reason if reason else "referência invalidada após movimentação",
                    "tone": "blocked",
                    "color": "#EF4444",
                }
        except Exception:
            pass

    return {
        "code": "pendente",
        "label": "Pendente",
        "subtext": "estime e salve o plano na medição",
        "tone": "warning",
        "color": "#F59E0B",
    }


# ============================================================================
# Configuração de Pipeline, Execução e Confirmação do Operador
# ============================================================================


@dataclass
class PipelineConfigBundle:
    """Agrupa configurações completas do pipeline de medição."""

    rect_config: RectificationConfig = field(default_factory=RectificationConfig)
    use_auto_disparity: bool = True
    range_min_z_m: float = 0.25
    range_max_z_m: float = 1.50
    sgbm_config: SGBMConfig = field(default_factory=SGBMConfig)
    depth_config: DepthConfig = field(default_factory=DepthConfig)
    reconstruction_config: ReconstructionConfig = field(default_factory=ReconstructionConfig)
    measurement_config: MeasurementConfig = field(default_factory=MeasurementConfig)
    packaging_params: PackagingParams = field(default_factory=PackagingParams)
    use_bg_for_ransac: bool = False
    max_display_points: int = 15000
    projection_space: str = "original_left"

    def to_dict(self) -> Dict[str, Any]:
        """Converte parâmetros relevantes para dicionário serializável."""
        rc = self.reconstruction_config
        return {
            "rectification": {
                "alpha": float(self.rect_config.alpha),
                "zero_disparity": bool(self.rect_config.zero_disparity),
            },
            "disparity": {
                "use_auto_disparity": bool(self.use_auto_disparity),
                "range_min_z_m": float(self.range_min_z_m),
                "range_max_z_m": float(self.range_max_z_m),
                "min_disparity": int(self.sgbm_config.min_disparity),
                "num_disparities": int(self.sgbm_config.num_disparities),
                "block_size": int(self.sgbm_config.block_size),
                "p1": self.sgbm_config.p1,
                "p2": self.sgbm_config.p2,
                "disp12_max_diff": int(self.sgbm_config.disp12_max_diff),
                "uniqueness_ratio": int(self.sgbm_config.uniqueness_ratio),
                "speckle_window_size": int(self.sgbm_config.speckle_window_size),
                "speckle_range": int(self.sgbm_config.speckle_range),
                "pre_filter_cap": int(self.sgbm_config.pre_filter_cap),
                "mode": str(self.sgbm_config.mode),
                "use_grayscale": bool(self.sgbm_config.use_grayscale),
                "use_conservative_masks": bool(self.sgbm_config.use_conservative_masks),
                "compute_lrc": bool(self.sgbm_config.compute_lrc),
                "apply_lrc_filter": bool(self.sgbm_config.apply_lrc_filter),
                "lrc_max_diff_px": float(self.sgbm_config.lrc_max_diff_px),
            },
            "depth": {
                "min_depth_m": float(self.depth_config.min_depth_m),
                "max_depth_m": float(self.depth_config.max_depth_m),
            },
            "reconstruction": {
                "segmentation_strategy": rc.segmentation.strategy,
                "roi_xywh": list(rc.segmentation.roi_xywh) if rc.segmentation.roi_xywh else None,
                "diff_threshold": float(rc.segmentation.diff_threshold),
                "use_otsu": bool(rc.segmentation.use_otsu),
                "min_hsv_value": int(rc.segmentation.min_hsv_value),
                "min_hsv_saturation": int(rc.segmentation.min_hsv_saturation),
                "morph_open_ksize": int(rc.segmentation.morph_open_ksize),
                "morph_close_ksize": int(rc.segmentation.morph_close_ksize),
                "min_area_px": int(rc.segmentation.min_area_px),
                "component_selection": str(rc.segmentation.component_selection),
                "plane_method": str(rc.plane_method),
                "board_thickness_mm": float(rc.chessboard_plane.board_thickness_m * 1000.0),
                "ransac_distance_threshold_mm": float(rc.ransac_plane.distance_threshold_m * 1000.0),
                "ransac_max_iterations": int(rc.ransac_plane.max_iterations),
                "ransac_min_inliers": int(rc.ransac_plane.min_inliers),
                "reject_object_face": bool(rc.ransac_plane.reject_object_face),
                "use_bg_for_ransac": bool(self.use_bg_for_ransac),
                "reject_below_plane": bool(rc.filtering.reject_below_plane),
                "below_plane_tolerance_mm": float(rc.filtering.below_plane_tolerance_m * 1000.0),
                "remove_plane_points": bool(rc.filtering.remove_plane_points),
                "plane_distance_threshold_mm": float(rc.filtering.plane_distance_threshold_m * 1000.0),
                "enable_sor": bool(rc.filtering.enable_sor),
                "sor_k_neighbors": int(rc.filtering.sor_k_neighbors),
                "sor_std_ratio": float(rc.filtering.sor_std_ratio),
                "preserve_extremities": bool(rc.filtering.preserve_extremities),
                "enable_cluster_removal": bool(rc.filtering.enable_cluster_removal),
                "cluster_radius_mm": float(rc.filtering.cluster_radius_m * 1000.0),
                "min_cluster_points": int(rc.filtering.min_cluster_points),
            },
            "packaging": {
                "margin_per_face_cm": float(self.packaging_params.margin_per_face_cm),
                "wall_thickness_cm": float(self.packaging_params.wall_thickness_cm),
                "min_occupancy_threshold_pct": float(self.packaging_params.min_occupancy_threshold_pct),
            },
            "projection_space": self.projection_space,
        }


def compute_pipeline_config_hash(
    cfg: PipelineConfigBundle,
    session: PhysicalSessionState,
) -> str:
    """Calcula hash SHA-256 determinístico da configuração e referências ativas."""
    payload = {
        "config": cfg.to_dict(),
        "setup_id": session.setup_id,
        "calibration_fingerprint": session.calibration_fingerprint,
        "background_pair_id": session.background_pair_id,
        "background_captured_at": session.background_captured_at,
        "plane_reference_captured_at": session.plane_reference_captured_at,
        "plane_invalidated": (
            session.plane_reference.metadata.invalidated
            if session.plane_reference is not None
            else None
        ),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class OperatorConfirmationRecord:
    """Registro explícito de revisão do operador para casos ``estimated_requires_review``."""

    confirmed: bool
    confirmed_at: str
    capture_id: str
    measurement_id: str
    config_hash: str
    operator_note: str
    review_codes_acknowledged: List[str]
    released_after_operator_review: bool = True
    dimensional_accuracy_validated: bool = False
    disclaimer: str = DEFAULT_OPERATOR_CONFIRMATION_DISCLAIMER
    recommendation: Optional[RecommendationResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializa o registro de confirmação para JSON."""
        return {
            "confirmed": bool(self.confirmed),
            "confirmed_at": self.confirmed_at,
            "capture_id": self.capture_id,
            "measurement_id": self.measurement_id,
            "config_hash": self.config_hash,
            "operator_note": self.operator_note,
            "review_codes_acknowledged": list(self.review_codes_acknowledged),
            "released_after_operator_review": bool(self.released_after_operator_review),
            "dimensional_accuracy_validated": False,
            "disclaimer": self.disclaimer,
        }


@dataclass
class PipelineRunBundle:
    """Resultado completo de uma execução do pipeline associado a captura e sessão."""

    measurement_id: str
    capture_id: str
    config_hash: str
    created_at: str
    source_kind: str
    source_label: str
    is_offline_diagnostic: bool
    is_synthetic: bool
    session_snapshot: Dict[str, Any]
    params_snapshot: Dict[str, Any]
    pair: StereoPair
    rectification: Optional[RectificationResult] = None
    disparity: Optional[DisparityResult] = None
    depth: Optional[DepthResult] = None
    reconstruction: Optional[ReconstructionResult] = None
    measurement: Optional[MeasurementResult] = None
    projection_original: Optional[BoundingBoxProjectionResult] = None
    projection_rectified: Optional[BoundingBoxProjectionResult] = None
    left_annotated_original_bgr: Optional[np.ndarray] = None
    left_annotated_rectified_bgr: Optional[np.ndarray] = None
    operator_confirmation: Optional[OperatorConfirmationRecord] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)
    range_estimate: Optional[DisparityRangeEstimate] = None
    error_message: Optional[str] = None

    @property
    def effective_recommendation(self) -> Optional[RecommendationResult]:
        """Retorna a recomendação automática ou a sugestão liberada após revisão."""
        if self.measurement is None or not self.measurement.success:
            return None
        if self.measurement.recommendation is not None:
            return self.measurement.recommendation
        if (
            self.operator_confirmation is not None
            and self.operator_confirmation.confirmed
            and self.operator_confirmation.released_after_operator_review
        ):
            return self.operator_confirmation.recommendation
        return None

    @property
    def recommendation_is_operator_confirmed(self) -> bool:
        """Indica se a recomendação visível veio de confirmação explícita após revisão."""
        return bool(
            self.measurement is not None
            and self.measurement.recommendation is None
            and self.operator_confirmation is not None
            and self.operator_confirmation.confirmed
            and self.operator_confirmation.recommendation is not None
        )


def confirm_operator_review_for_measurement(
    run: PipelineRunBundle,
    packaging_params: PackagingParams,
    operator_note: str = "",
    recommender: Optional[PackageRecommender] = None,
) -> OperatorConfirmationRecord:
    """Libera consulta de sugestão de embalagem após revisão explícita do operador.

    Regras de segurança inegociáveis:
        - Nunca contorna bloqueios de ``MeasurementEligibility``.
        - Nunca contorna status ``BLOCKED``.
        - Nunca contorna incompatibilidade geométrica conhecida (``known_incompatible``).
        - Nunca marca a medição como fisicamente validada.
    """
    meas = run.measurement
    if meas is None:
        raise ValueError("Nenhuma medição disponível para confirmação do operador.")
    if not meas.eligibility.eligible:
        raise ValueError(
            "Bloqueio de MeasurementEligibility não pode ser contornado pela confirmação do operador."
        )
    if meas.quality_status == MeasurementQualityStatus.BLOCKED or not meas.success or meas.bounding_box is None:
        raise ValueError(
            "Medição bloqueada ou sem bounding box válida não permite consulta de embalagem."
        )
    if meas.physical_compatibility_status == "known_incompatible":
        raise ValueError(
            "Incompatibilidade geométrica conhecida não pode ser contornada pela confirmação do operador."
        )
    if meas.quality_status != MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW:
        raise ValueError(
            "Confirmação explícita aplica-se apenas a medições no estado 'estimated_requires_review'."
        )

    rec = recommend_packaging_for_obb(
        obb=meas.bounding_box,
        recommender=recommender,
        packaging_params=packaging_params,
    )
    review_codes = (
        list(meas.recommendation_readiness.review_codes)
        if meas.recommendation_readiness is not None
        else list(meas.quality.review_codes)
    )
    record = OperatorConfirmationRecord(
        confirmed=True,
        confirmed_at=_now_iso(),
        capture_id=run.capture_id,
        measurement_id=run.measurement_id,
        config_hash=run.config_hash,
        operator_note=str(operator_note or "").strip(),
        review_codes_acknowledged=review_codes,
        released_after_operator_review=True,
        dimensional_accuracy_validated=False,
        disclaimer=DEFAULT_OPERATOR_CONFIRMATION_DISCLAIMER,
        recommendation=rec,
    )
    run.operator_confirmation = record
    return record


# ============================================================================
# Execução Integrada do Pipeline Completo (Issues #3 -> #6)
# ============================================================================


def run_full_measurement_pipeline(
    pair: StereoPair,
    calibration: StereoCalibrationResult,
    session: PhysicalSessionState,
    config: PipelineConfigBundle,
    capture_id: str,
    source_kind: str = "live_capture",
    source_label: str = "Captura ao vivo",
    is_offline_diagnostic: bool = False,
    is_synthetic: bool = False,
    chessboard_pair: Optional[StereoPair] = None,
    recommender: Optional[PackageRecommender] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> PipelineRunBundle:
    """Executa o pipeline completo sobre o par capturado e associa à sessão."""
    import time

    def _notify(frac: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(float(frac), msg)

    t_start = time.perf_counter()
    meas_id = generate_measurement_id()
    cfg_hash = compute_pipeline_config_hash(config, session)

    bundle = PipelineRunBundle(
        measurement_id=meas_id,
        capture_id=str(capture_id),
        config_hash=cfg_hash,
        created_at=_now_iso(),
        source_kind=str(source_kind),
        source_label=str(source_label),
        is_offline_diagnostic=bool(is_offline_diagnostic),
        is_synthetic=bool(is_synthetic),
        session_snapshot=session.to_metadata_dict(),
        params_snapshot=config.to_dict(),
        pair=pair,
    )

    try:
        _notify(0.08, "Validando resolução e retificação epipolar...")
        exp_w, exp_h = int(calibration.image_size[0]), int(calibration.image_size[1])
        act_w, act_h = int(pair.left.shape[1]), int(pair.left.shape[0])
        if (act_w, act_h) != (exp_w, exp_h) or (pair.right.shape[1], pair.right.shape[0]) != (exp_w, exp_h):
            bundle.error_message = (
                f"Incompatibilidade de resolução entre as imagens ({act_w}x{act_h}) e a calibração "
                f"ativa ({exp_w}x{exp_h})."
            )
            return bundle

        rectifier = StereoRectifier()
        rect_res = rectifier.rectify_pair(
            pair.left,
            pair.right,
            calibration,
            config.rect_config,
        )
        bundle.rectification = rect_res
        bundle.timings_ms["rectification"] = float(rect_res.remap_time_ms)

        _notify(0.24, "Calculando mapa de disparidade StereoSGBM...")
        sgbm_cfg = config.sgbm_config
        range_est: Optional[DisparityRangeEstimate] = None
        if config.use_auto_disparity:
            range_est = estimate_disparity_range(
                maps=rect_res.maps,
                min_depth_m=float(config.range_min_z_m),
                max_depth_m=float(config.range_max_z_m),
            )
            sgbm_cfg = SGBMConfig(
                min_disparity=range_est.min_disparity,
                num_disparities=range_est.num_disparities,
                block_size=config.sgbm_config.block_size,
                p1=config.sgbm_config.p1,
                p2=config.sgbm_config.p2,
                disp12_max_diff=config.sgbm_config.disp12_max_diff,
                uniqueness_ratio=config.sgbm_config.uniqueness_ratio,
                speckle_window_size=config.sgbm_config.speckle_window_size,
                speckle_range=config.sgbm_config.speckle_range,
                pre_filter_cap=config.sgbm_config.pre_filter_cap,
                mode=config.sgbm_config.mode,
                use_grayscale=config.sgbm_config.use_grayscale,
                use_conservative_masks=config.sgbm_config.use_conservative_masks,
                compute_lrc=config.sgbm_config.compute_lrc,
                apply_lrc_filter=config.sgbm_config.apply_lrc_filter,
                lrc_max_diff_px=config.sgbm_config.lrc_max_diff_px,
            )
        bundle.range_estimate = range_est

        disp_res = compute_disparity(
            rect_res.left_rectified,
            rect_res.right_rectified,
            config=sgbm_cfg,
            valid_mask_left=rect_res.valid_mask_left,
            valid_mask_right=rect_res.valid_mask_right,
        )
        bundle.disparity = disp_res
        bundle.timings_ms["disparity"] = float(disp_res.compute_time_ms)
        bundle.timings_ms["lrc"] = float(disp_res.lrc_time_ms)

        _notify(0.42, "Reprojetando profundidade métrica via matriz Q...")
        depth_res = estimate_depth(disp_res, rect_res.maps, config.depth_config)
        bundle.depth = depth_res
        bundle.timings_ms["depth"] = float(depth_res.compute_time_ms)

        # Fundo opcional (somente quando estratégia ou RANSAC com fundo exigir e existir fundo)
        bg_rect: Optional[RectificationResult] = None
        bg_depth: Optional[DepthResult] = None
        recon_cfg = config.reconstruction_config
        needs_bg = recon_cfg.segmentation.strategy == "background_subtraction" or (
            recon_cfg.plane_method == "ransac" and config.use_bg_for_ransac
        )
        if needs_bg and session.background_pair is not None:
            _notify(0.55, "Processando captura de referência do fundo...")
            bg_pair = session.background_pair
            if bg_pair.left.shape[:2] == pair.left.shape[:2] and bg_pair.right.shape[:2] == pair.right.shape[:2]:
                bg_rect = rectifier.rectify_pair(
                    bg_pair.left,
                    bg_pair.right,
                    calibration,
                    config.rect_config,
                )
                if recon_cfg.plane_method == "ransac" and config.use_bg_for_ransac:
                    bg_disp = compute_disparity(
                        bg_rect.left_rectified,
                        bg_rect.right_rectified,
                        config=sgbm_cfg,
                        valid_mask_left=bg_rect.valid_mask_left,
                        valid_mask_right=bg_rect.valid_mask_right,
                    )
                    bg_depth = estimate_depth(bg_disp, bg_rect.maps, config.depth_config)
            else:
                bundle.error_message = (
                    "A captura de fundo selecionada tem resolução incompatível com o par atual."
                )
                return bundle

        _notify(0.68, "Executando segmentação 2D, plano de apoio e filtragem 3D...")
        recon_res = run_reconstruction_pipeline(
            rect_result=rect_res,
            depth_result=depth_res,
            config=recon_cfg,
            calibration=calibration,
            background_rect_result=bg_rect,
            background_depth_result=bg_depth,
            chessboard_pair=chessboard_pair,
            saved_plane_path=Path(session.plane_reference_path),
            expected_setup_id=session.setup_id,
            current_setup_id=session.setup_id,
            background_setup_id=session.background_setup_id,
            background_calibration_fingerprint=session.background_calibration_fingerprint,
            require_physical_table_reference=True,
        )
        bundle.reconstruction = recon_res
        bundle.timings_ms["segmentation"] = float(recon_res.segmentation.compute_time_ms)
        bundle.timings_ms["plane"] = float(recon_res.plane_result.compute_time_ms)
        bundle.timings_ms["filtering"] = float(recon_res.filter_result.compute_time_ms)
        bundle.timings_ms["reconstruction_total"] = float(recon_res.total_time_ms)

        _notify(0.84, "Estimando Bounding Box 3D, qualidade e recomendação...")
        meas_res = measure_object_from_reconstruction(
            reconstruction=recon_res,
            measurement_config=config.measurement_config,
            recommender=recommender,
            packaging_params=config.packaging_params,
            run_recommendation=True,
            is_synthetic=bool(is_synthetic),
            is_offline_diagnostic=bool(is_offline_diagnostic),
        )
        bundle.measurement = meas_res
        bundle.timings_ms["measurement"] = float(meas_res.compute_time_ms)

        _notify(0.94, "Projetando Bounding Box 3D nas imagens...")
        if meas_res.success and meas_res.bounding_box is not None:
            obb = meas_res.bounding_box
            tag_txt = (
                "OBB 3D (Estimativa - Requer Revisao)"
                if meas_res.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW
                else "OBB 3D (Estimativa)"
            )
            proj_orig = project_bounding_box_to_original_left(
                obb=obb,
                R1=rect_res.maps.R1,
                K_left=calibration.left_camera.camera_matrix,
                D_left=calibration.left_camera.dist_coeffs,
                image_size=calibration.image_size,
            )
            proj_rect = project_bounding_box_to_rectified_left(
                obb=obb,
                P1=rect_res.maps.P1,
                image_size=calibration.image_size,
            )
            bundle.projection_original = proj_orig
            bundle.projection_rectified = proj_rect
            bundle.left_annotated_original_bgr = render_bounding_box_projection(
                pair.left,
                obb=obb,
                projection=proj_orig,
                show_labels=True,
                tag_text=tag_txt,
            )
            bundle.left_annotated_rectified_bgr = render_bounding_box_projection(
                rect_res.left_rectified,
                obb=obb,
                projection=proj_rect,
                show_labels=True,
                tag_text=tag_txt,
            )

        bundle.timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
        _notify(1.0, "Processamento concluído.")
        return bundle

    except Exception as exc:
        logger.exception("Falha no pipeline integrado de medição: %s", exc)
        bundle.error_message = f"Falha durante o processamento do pipeline: {exc}"
        bundle.timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
        return bundle


def build_pipeline_bundle_from_results(
    pair: StereoPair,
    rect_result: RectificationResult,
    reconstruction: ReconstructionResult,
    measurement: MeasurementResult,
    session: PhysicalSessionState,
    config: PipelineConfigBundle,
    capture_id: str,
    source_kind: str = "synthetic_diagnostic",
    source_label: str = "Cenário sintético controlado",
    is_offline_diagnostic: bool = True,
    is_synthetic: bool = True,
    calibration: Optional[StereoCalibrationResult] = None,
    disparity: Optional[DisparityResult] = None,
    depth: Optional[DepthResult] = None,
) -> PipelineRunBundle:
    """Empacota resultados já calculados (ex.: cenários sintéticos) em ``PipelineRunBundle``."""
    bundle = PipelineRunBundle(
        measurement_id=generate_measurement_id("synth" if is_synthetic else "diag"),
        capture_id=str(capture_id),
        config_hash=compute_pipeline_config_hash(config, session),
        created_at=_now_iso(),
        source_kind=source_kind,
        source_label=source_label,
        is_offline_diagnostic=is_offline_diagnostic,
        is_synthetic=is_synthetic,
        session_snapshot=session.to_metadata_dict(),
        params_snapshot=config.to_dict(),
        pair=pair,
        rectification=rect_result,
        disparity=disparity,
        depth=depth,
        reconstruction=reconstruction,
        measurement=measurement,
        timings_ms={
            "reconstruction_total": float(reconstruction.total_time_ms),
            "measurement": float(measurement.compute_time_ms),
            "total": float(reconstruction.total_time_ms + measurement.compute_time_ms),
        },
    )

    if measurement.success and measurement.bounding_box is not None:
        obb = measurement.bounding_box
        tag_txt = (
            "OBB 3D (Sintetico - Requer Revisao)"
            if measurement.quality_status == MeasurementQualityStatus.ESTIMATED_REQUIRES_REVIEW
            else "OBB 3D (Sintetico)"
        )
        proj_rect = project_bounding_box_to_rectified_left(
            obb=obb,
            P1=rect_result.maps.P1,
            image_size=rect_result.maps.image_size,
        )
        bundle.projection_rectified = proj_rect
        bundle.left_annotated_rectified_bgr = render_bounding_box_projection(
            rect_result.left_rectified,
            obb=obb,
            projection=proj_rect,
            show_labels=True,
            tag_text=tag_txt,
        )
        if calibration is not None:
            proj_orig = project_bounding_box_to_original_left(
                obb=obb,
                R1=rect_result.maps.R1,
                K_left=calibration.left_camera.camera_matrix,
                D_left=calibration.left_camera.dist_coeffs,
                image_size=calibration.image_size,
            )
            bundle.projection_original = proj_orig
            bundle.left_annotated_original_bgr = render_bounding_box_projection(
                pair.left,
                obb=obb,
                projection=proj_orig,
                show_labels=True,
                tag_text=tag_txt,
            )
        else:
            bundle.projection_original = proj_rect
            bundle.left_annotated_original_bgr = bundle.left_annotated_rectified_bgr.copy()

    return bundle


# ============================================================================
# Inicialização Compartilhada do session_state (Streamlit)
# ============================================================================


def ensure_app_session_state(state: Optional[Any] = None) -> PhysicalSessionState:
    """Inicializa todas as chaves compartilhadas no ``st.session_state`` de forma idempotente."""
    import streamlit as st

    target = state if state is not None else st.session_state

    defaults: Dict[str, Any] = {
        "stereo_camera": None,
        "camera_streaming": False,
        "left_camera_index": "0",
        "right_camera_index": "2",
        "resolution_label": "1280 × 720 (HD)",
        "margin_per_face": DEFAULT_MARGIN_PER_FACE,
        "wall_thickness": DEFAULT_WALL_THICKNESS,
        "min_occupancy_threshold": DEFAULT_MIN_OCCUPANCY_THRESHOLD,
        "captured_pair": None,
        "captured_pair_label": "Par capturado",
        "captured_pair_source_kind": "none",
        "captured_pair_is_offline": False,
        "active_capture_id": None,
        "active_pipeline_run": None,
        "last_live_pair": None,
        "live_frame_timestamps": [],
        "live_fps_estimate": 0.0,
        "camera_error": None,
        "active_calibration_path": None,
        "calibration_result": None,
        "video_recorder": None,
        "last_recording_info": None,
        "last_export_bundle": None,
        "session_notice": None,
    }
    for k, v in defaults.items():
        if k not in target:
            target[k] = v

    session: Optional[PhysicalSessionState] = target.get("physical_session")
    if session is None:
        session = PhysicalSessionState(
            left_camera_source=str(target.get("left_camera_index", "0")),
            right_camera_source=str(target.get("right_camera_index", "2")),
        )
        # Pré-carrega calibração padrão se existir
        calib_files = list_calibration_files()
        default_calib_path = (
            CALIBRATION_DIR / "stereo_calibration.npz"
            if (CALIBRATION_DIR / "stereo_calibration.npz").exists()
            else (calib_files[0] if calib_files else None)
        )
        if default_calib_path is not None and default_calib_path.exists():
            try:
                loaded_calib = StereoCalibrationResult.load(default_calib_path)
                target["calibration_result"] = loaded_calib
                target["active_calibration_path"] = str(default_calib_path)
                session.apply_calibration(loaded_calib, default_calib_path)
            except Exception as exc:
                logger.debug("Não foi possível pré-carregar calibração padrão: %s", exc)
        target["physical_session"] = session
    elif target.get("calibration_result") is not None and session.calibration_fingerprint is None:
        cpath = Path(target.get("active_calibration_path") or (CALIBRATION_DIR / "stereo_calibration.npz"))
        session.apply_calibration(target["calibration_result"], cpath)

    return session
