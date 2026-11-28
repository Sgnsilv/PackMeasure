"""Módulo de calibração geométrica individual e estéreo do PackMeasure.

Fornece detecção de cantos de tabuleiro de xadrez (com findChessboardCornersSB
e fallback subpixel), estimativa dos parâmetros intrínsecos de cada câmera via
método de Zhang, calibração estéreo da pose relativa (R, T, E, F) com
CALIB_FIX_INTRINSIC, cálculo de métricas de qualidade (RMS, erros de reprojeção,
erros epipolares, baseline) e persistência padronizada em arquivos .npz.

Convenção de Coordenadas Estéreo:
    A transformação estéreo segue o padrão OpenCV:
        P_right = R * P_left + T
    onde:
        - P_left: coordenadas 3D de um ponto no referencial da câmera esquerda (metros).
        - P_right: coordenadas 3D do mesmo ponto no referencial da câmera direita (metros).
        - R: matriz ortogonal de rotação 3x3 da câmera esquerda para a direita.
        - T: vetor de translação 3x1 (metros) do centro da câmera esquerda para
             o centro da câmera direita expresso nas coordenadas da câmera direita.
        - Baseline: norma euclidiana ||T|| (metros).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.capture import PackMeasureError, StereoPair

logger = logging.getLogger(__name__)

# Versão do esquema de persistência
CALIBRATION_STORAGE_VERSION = "1.0"


# ============================================================================
# Exceções Customizadas
# ============================================================================


class CalibrationError(PackMeasureError):
    """Exceção base para operações de calibração geométrica."""

    pass


class CornerDetectionError(CalibrationError):
    """Falha na detecção ou ordenação dos cantos do padrão de calibração."""

    pass


class InsufficientPairsError(CalibrationError):
    """Número insuficiente de pares válidos para executar a calibração."""

    pass


class CalibrationPersistenceError(CalibrationError):
    """Falha ao carregar, validar ou gravar parâmetros de calibração."""

    pass


# ============================================================================
# Modelos de Dados e Configurações
# ============================================================================


@dataclass
class ChessboardConfig:
    """Configuração geométrica do tabuleiro de xadrez de calibração.

    Attributes:
        columns: Número de cantos internos ao longo da largura (eixo X). Padrão 9.
        rows: Número de cantos internos ao longo da altura (eixo Y). Padrão 6.
        square_size_x: Dimensão física do lado do quadrado no eixo X em metros.
        square_size_y: Dimensão física do lado do quadrado no eixo Y em metros.
    """

    columns: int = 9
    rows: int = 6
    square_size_x: float = 0.024  # 24 mm nominais
    square_size_y: float = 0.024  # 24 mm nominais

    @property
    def pattern_size(self) -> Tuple[int, int]:
        """Retorna a tupla (colunas, linhas) de cantos internos para o OpenCV."""
        return self.columns, self.rows

    @property
    def total_corners(self) -> int:
        """Quantidade total de cantos internos esperados."""
        return self.columns * self.rows

    def generate_object_points(self) -> np.ndarray:
        """Gera a malha planar 3D de pontos teóricos do tabuleiro (plano Z=0).

        Os pontos seguem a ordem raster (linha a linha) utilizada pelo OpenCV:
        (x_0, y_0, 0), (x_1, y_0, 0), ..., (x_{w-1}, y_{h-1}, 0).

        Returns:
            np.ndarray: Matriz de coordenadas 3D com shape (N, 3) e dtype float32,
                        onde as unidades estão em metros.
        """
        objp = np.zeros((self.total_corners, 3), dtype=np.float32)
        grid = np.mgrid[0 : self.columns, 0 : self.rows].T.reshape(-1, 2)
        objp[:, 0] = grid[:, 0] * self.square_size_x
        objp[:, 1] = grid[:, 1] * self.square_size_y
        objp[:, 2] = 0.0
        return objp


@dataclass
class CornerDetectionResult:
    """Resultado da detecção de cantos em uma única imagem."""

    found: bool
    corners: Optional[np.ndarray] = None  # shape (N, 1, 2), float32
    method_used: str = "none"
    annotated_image: Optional[np.ndarray] = None
    error_message: Optional[str] = None


@dataclass
class StereoCornerResult:
    """Resultado da detecção e correspondência de cantos em um par estéreo."""

    pair_id: str
    left: CornerDetectionResult
    right: CornerDetectionResult
    is_valid: bool
    rejection_reason: Optional[str] = None


@dataclass
class CameraCalibrationResult:
    """Resultado da calibração monocular de uma câmera (método de Zhang).

    Attributes:
        camera_id: Rótulo identificador da câmera (ex: 'left' ou 'right').
        rms: Erro RMS global retornado pelo OpenCV (em pixels).
        camera_matrix: Matriz intrínseca K (3x3 float64).
        dist_coeffs: Coeficientes de distorção (1x5 ou 5x1 float64).
        rvecs: Lista de vetores de rotação por imagem.
        tvecs: Lista de vetores de translação por imagem.
        per_view_reprojection_errors: Erro RMS de reprojeção para cada imagem (pixels).
        mean_reprojection_error: Média dos erros de reprojeção (pixels).
    """

    camera_id: str
    rms: float
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rvecs: List[np.ndarray]
    tvecs: List[np.ndarray]
    per_view_reprojection_errors: List[float]
    mean_reprojection_error: float


@dataclass
class StereoCalibrationResult:
    """Resultado completo da calibração intrínseca e extrínseca do par estéreo.

    Attributes:
        left_camera: Resultados intrínsecos da câmera esquerda.
        right_camera: Resultados intrínsecos da câmera direita.
        R: Matriz de rotação relativa da câmera esquerda para a direita (3x3).
        T: Vetor de translação da câmera esquerda para a direita em metros (3x1).
        E: Matriz essencial (3x3).
        F: Matriz fundamental (3x3).
        stereo_rms: Erro RMS global da calibração estéreo (pixels).
        baseline_meters: Distância física entre as câmeras ||T|| em metros.
        baseline_cm: Distância física entre as câmeras ||T|| em centímetros.
        mean_epipolar_error: Erro médio de distância ponto-linha epipolar (pixels).
        per_view_epipolar_errors: Erro epipolar médio por par de imagens (pixels).
        image_size: Resolução original (largura, altura) em pixels.
        chessboard_config: Configuração do tabuleiro utilizada.
        num_pairs: Quantidade de pares válidos utilizados.
        pair_ids: Identificadores dos pares utilizados.
        calibration_date: Data e hora da calibração no formato ISO.
        storage_version: Versão do esquema de armazenamento de dados.
    """

    left_camera: CameraCalibrationResult
    right_camera: CameraCalibrationResult
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    stereo_rms: float
    baseline_meters: float
    baseline_cm: float
    mean_epipolar_error: float
    per_view_epipolar_errors: List[float]
    image_size: Tuple[int, int]
    chessboard_config: ChessboardConfig
    num_pairs: int
    pair_ids: List[str]
    calibration_date: str = field(
        default_factory=lambda: datetime.now().astimezone().isoformat()
    )
    storage_version: str = CALIBRATION_STORAGE_VERSION

    def save(self, filepath: Union[str, Path]) -> Path:
        """Serializa os parâmetros de calibração em formato .npz.

        Args:
            filepath: Caminho de destino para gravação do arquivo.

        Returns:
            Path: Caminho absoluto do arquivo gravado.

        Raises:
            CalibrationPersistenceError: Se a escrita em disco falhar.
        """
        dest = Path(filepath)
        dest.parent.mkdir(parents=True, exist_ok=True)

        try:
            np.savez_compressed(
                str(dest),
                # Metadados
                storage_version=self.storage_version,
                calibration_date=self.calibration_date,
                num_pairs=self.num_pairs,
                pair_ids=np.array(self.pair_ids, dtype=object),
                image_size=np.array(self.image_size, dtype=np.int32),
                chessboard_columns=self.chessboard_config.columns,
                chessboard_rows=self.chessboard_config.rows,
                square_size_x=self.chessboard_config.square_size_x,
                square_size_y=self.chessboard_config.square_size_y,
                # Parâmetros Câmera Esquerda
                K_left=self.left_camera.camera_matrix,
                D_left=self.left_camera.dist_coeffs,
                rms_left=self.left_camera.rms,
                mean_reproj_left=self.left_camera.mean_reprojection_error,
                reproj_errors_left=np.array(self.left_camera.per_view_reprojection_errors, dtype=np.float64),
                # Parâmetros Câmera Direita
                K_right=self.right_camera.camera_matrix,
                D_right=self.right_camera.dist_coeffs,
                rms_right=self.right_camera.rms,
                mean_reproj_right=self.right_camera.mean_reprojection_error,
                reproj_errors_right=np.array(self.right_camera.per_view_reprojection_errors, dtype=np.float64),
                # Geometria Estéreo
                R=self.R,
                T=self.T,
                E=self.E,
                F=self.F,
                stereo_rms=self.stereo_rms,
                baseline_meters=self.baseline_meters,
                baseline_cm=self.baseline_cm,
                mean_epipolar_error=self.mean_epipolar_error,
                per_view_epipolar_errors=np.array(self.per_view_epipolar_errors, dtype=np.float64),
            )
            logger.info("Calibração estéreo salva com sucesso em %s", dest)
            return dest.resolve()
        except Exception as exc:
            raise CalibrationPersistenceError(f"Falha ao salvar calibração em {dest}: {exc}") from exc

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> StereoCalibrationResult:
        """Carrega e valida parâmetros de calibração salvos em arquivo .npz.

        Args:
            filepath: Caminho do arquivo .npz a ser carregado.

        Returns:
            StereoCalibrationResult: Instância restaurada e validada.

        Raises:
            CalibrationPersistenceError: Se o arquivo não existir, estiver corrompido
                ou não contiver os campos e dimensões obrigatórios.
        """
        source = Path(filepath)
        if not source.exists():
            raise CalibrationPersistenceError(f"Arquivo de calibração não encontrado: {source}")

        try:
            with np.load(str(source), allow_pickle=True) as data:
                required_keys = [
                    "K_left", "D_left", "K_right", "D_right",
                    "R", "T", "E", "F",
                    "stereo_rms", "baseline_meters", "image_size",
                ]
                missing = [k for k in required_keys if k not in data]
                if missing:
                    raise CalibrationPersistenceError(
                        f"Arquivo .npz incompleto, chaves faltantes: {missing}"
                    )

                img_size = tuple(data["image_size"].tolist())
                cols = int(data.get("chessboard_columns", 9))
                rows = int(data.get("chessboard_rows", 6))
                sq_x = float(data.get("square_size_x", 0.024))
                sq_y = float(data.get("square_size_y", 0.024))
                cfg = ChessboardConfig(columns=cols, rows=rows, square_size_x=sq_x, square_size_y=sq_y)

                left_calib = CameraCalibrationResult(
                    camera_id="left",
                    rms=float(data.get("rms_left", 0.0)),
                    camera_matrix=data["K_left"].astype(np.float64),
                    dist_coeffs=data["D_left"].astype(np.float64),
                    rvecs=[],
                    tvecs=[],
                    per_view_reprojection_errors=data.get("reproj_errors_left", np.array([])).tolist(),
                    mean_reprojection_error=float(data.get("mean_reproj_left", 0.0)),
                )

                right_calib = CameraCalibrationResult(
                    camera_id="right",
                    rms=float(data.get("rms_right", 0.0)),
                    camera_matrix=data["K_right"].astype(np.float64),
                    dist_coeffs=data["D_right"].astype(np.float64),
                    rvecs=[],
                    tvecs=[],
                    per_view_reprojection_errors=data.get("reproj_errors_right", np.array([])).tolist(),
                    mean_reprojection_error=float(data.get("mean_reproj_right", 0.0)),
                )

                pair_ids_arr = data.get("pair_ids", np.array([]))
                pair_ids = [str(pid) for pid in pair_ids_arr.tolist()] if hasattr(pair_ids_arr, "tolist") else []

                per_view_epi = data.get("per_view_epipolar_errors", np.array([])).tolist()

                result = cls(
                    left_camera=left_calib,
                    right_camera=right_calib,
                    R=data["R"].astype(np.float64),
                    T=data["T"].astype(np.float64),
                    E=data["E"].astype(np.float64),
                    F=data["F"].astype(np.float64),
                    stereo_rms=float(data["stereo_rms"]),
                    baseline_meters=float(data["baseline_meters"]),
                    baseline_cm=float(data.get("baseline_cm", float(data["baseline_meters"]) * 100.0)),
                    mean_epipolar_error=float(data.get("mean_epipolar_error", 0.0)),
                    per_view_epipolar_errors=per_view_epi,
                    image_size=(int(img_size[0]), int(img_size[1])),
                    chessboard_config=cfg,
                    num_pairs=int(data.get("num_pairs", len(pair_ids))),
                    pair_ids=pair_ids,
                    calibration_date=str(data.get("calibration_date", "")),
                    storage_version=str(data.get("storage_version", CALIBRATION_STORAGE_VERSION)),
                )

                # Validações estruturais de integridade das matrizes
                if result.R.shape != (3, 3):
                    raise CalibrationPersistenceError(f"Matriz R inválida: shape={result.R.shape}, esperado (3, 3)")
                if result.T.shape not in ((3, 1), (3,)):
                    raise CalibrationPersistenceError(f"Vetor T inválido: shape={result.T.shape}, esperado (3, 1)")
                if result.left_camera.camera_matrix.shape != (3, 3):
                    raise CalibrationPersistenceError("Matriz intrínseca K_left inválida.")
                if result.right_camera.camera_matrix.shape != (3, 3):
                    raise CalibrationPersistenceError("Matriz intrínseca K_right inválida.")

                return result
        except Exception as exc:
            if isinstance(exc, CalibrationPersistenceError):
                raise
            raise CalibrationPersistenceError(f"Falha ao decodificar arquivo {source}: {exc}") from exc


# ============================================================================
# Detecção e Validação de Cantos
# ============================================================================


def detect_corners(
    image: np.ndarray,
    config: Optional[ChessboardConfig] = None,
    prefer_sb: bool = True,
    annotate: bool = False,
) -> CornerDetectionResult:
    """Detecta cantos internos do tabuleiro de xadrez em uma imagem individual.

    Utiliza preferencialmente cv2.findChessboardCornersSB (método baseado em
    setores, mais robusto a ruídos e distorções). Caso não encontre ou prefer_sb
    seja False, utiliza cv2.findChessboardCorners clássico com refinamento
    subpixel via cv2.cornerSubPix.

    Trabalha com a imagem original sem redimensionamento para máxima precisão.

    Args:
        image: Imagem BGR ou tons de cinza (np.ndarray uint8).
        config: Configuração do tabuleiro. Se None, usa padrão (9x6, 24mm).
        prefer_sb: Se True, tenta findChessboardCornersSB antes do fallback.
        annotate: Se True, gera imagem anotada com cv2.drawChessboardCorners.

    Returns:
        CornerDetectionResult: Detalhes da detecção, cantos com shape (N, 1, 2) float32.
    """
    if image is None or image.size == 0:
        return CornerDetectionResult(
            found=False,
            error_message="Imagem vazia ou nula fornecida.",
        )

    if config is None:
        config = ChessboardConfig()

    pattern_size = config.pattern_size

    # Conversão para escala de cinza
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    corners: Optional[np.ndarray] = None
    method_used = "none"
    found = False

    # 1. Tentativa primária: findChessboardCornersSB
    if prefer_sb:
        try:
            # Flags recomendadas: ACCURACY para refinamento subpixel interno e NORMALIZE_IMAGE para variação de iluminação
            flags = cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
            ret_sb, corners_sb = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
            if ret_sb and corners_sb is not None and len(corners_sb) == config.total_corners:
                found = True
                method_used = "findChessboardCornersSB"
                corners = corners_sb.reshape(-1, 1, 2).astype(np.float32)
        except Exception as exc:
            logger.debug("findChessboardCornersSB falhou ou não suportado: %s", exc)

    # 2. Fallback clássico: findChessboardCorners + cornerSubPix
    if not found:
        try:
            flags = (
                cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK
            )
            ret_classic, corners_classic = cv2.findChessboardCorners(gray, pattern_size, flags=flags)
            if ret_classic and corners_classic is not None and len(corners_classic) == config.total_corners:
                # Refinamento subpixel
                subpix_criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    40,
                    0.001,
                )
                refined = cv2.cornerSubPix(
                    gray,
                    corners_classic,
                    winSize=(11, 11),
                    zeroZone=(-1, -1),
                    criteria=subpix_criteria,
                )
                found = True
                method_used = "findChessboardCorners+cornerSubPix"
                corners = refined.reshape(-1, 1, 2).astype(np.float32)
        except Exception as exc:
            logger.debug("findChessboardCorners clássico falhou: %s", exc)

    # Geração de imagem anotada se solicitado
    annotated_image: Optional[np.ndarray] = None
    if annotate:
        if len(image.shape) == 2:
            base_draw = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            base_draw = image.copy()

        if found and corners is not None:
            cv2.drawChessboardCorners(base_draw, pattern_size, corners, True)
        annotated_image = base_draw

    return CornerDetectionResult(
        found=found,
        corners=corners,
        method_used=method_used,
        annotated_image=annotated_image,
        error_message=None if found else "Padrão de xadrez não detectado na imagem.",
    )


def ensure_corner_ordering_consistency(
    corners_left: np.ndarray,
    corners_right: np.ndarray,
    config: ChessboardConfig,
) -> Tuple[np.ndarray, np.ndarray, bool, Optional[str]]:
    """Garante a correspondência consistente da ordenação dos cantos entre as câmeras.

    Em pares estéreo com orientação coplanar geral, os vetores diretores dos
    cantos ao longo das linhas e colunas devem apontar na mesma direção nas
    duas imagens. Caso o detector do OpenCV encontre os cantos com rotação de 180°
    em uma das câmeras, a ordem é corrigida.

    Args:
        corners_left: Cantos da câmera esquerda com shape (N, 1, 2).
        corners_right: Cantos da câmera direita com shape (N, 1, 2).
        config: Configuração do tabuleiro de xadrez.

    Returns:
        Tupla (corners_left, corners_right_ajustados, consistente, motivo_se_invalido).
    """
    cols = config.columns
    total = config.total_corners

    c_l = corners_left.reshape(-1, 2)
    c_r = corners_right.reshape(-1, 2)

    if len(c_l) != total or len(c_r) != total:
        return corners_left, corners_right, False, "Número de cantos difere do esperado."

    # Vetor horizontal na primeira linha (ponto 0 -> ponto cols-1)
    vx_l = c_l[cols - 1] - c_l[0]
    vx_r = c_r[cols - 1] - c_r[0]

    # Vetor vertical na primeira coluna (ponto 0 -> ponto cols)
    vy_l = c_l[cols] - c_l[0]
    vy_r = c_r[cols] - c_r[0]

    dot_x = float(np.dot(vx_l, vx_r))
    dot_y = float(np.dot(vy_l, vy_r))

    # Se ambos os produtos escalares forem negativos, a câmera direita está invertida em 180°
    if dot_x < 0 and dot_y < 0:
        logger.debug("Inversão de 180° detectada na ordenação dos cantos direitos. Ajustando ordem...")
        c_r_corr = np.ascontiguousarray(c_r[::-1])
        c_r = c_r_corr

        # Recalcula após reversão
        vx_r = c_r[cols - 1] - c_r[0]
        vy_r = c_r[cols] - c_r[0]
        dot_x = float(np.dot(vx_l, vx_r))
        dot_y = float(np.dot(vy_l, vy_r))

    # Verifica se os vetores agora são coerentes
    if dot_x <= 0 or dot_y <= 0:
        return (
            corners_left,
            c_r.reshape(-1, 1, 2).astype(np.float32),
            False,
            f"Alinhamento dos cantos incoerente entre câmeras (dot_x={dot_x:.1f}, dot_y={dot_y:.1f}).",
        )

    return (
        corners_left,
        c_r.reshape(-1, 1, 2).astype(np.float32),
        True,
        None,
    )


def detect_stereo_corners(
    left_image: np.ndarray,
    right_image: np.ndarray,
    config: Optional[ChessboardConfig] = None,
    pair_id: str = "",
    prefer_sb: bool = True,
    annotate: bool = True,
) -> StereoCornerResult:
    """Realiza detecção e validação de cantos em um par de imagens estéreo.

    Rejeita pares onde apenas uma câmera detectou cantos, pares com ordenação
    inconsistente ou com resoluções incompatíveis.

    Args:
        left_image: Imagem da câmera esquerda.
        right_image: Imagem da câmera direita.
        config: Configuração do padrão do tabuleiro.
        pair_id: Identificador de rastreamento do par.
        prefer_sb: Se True, utiliza prioritariamente findChessboardCornersSB.
        annotate: Se True, inclui imagens com cantos desenhados.

    Returns:
        StereoCornerResult: Estrutura contendo o resultado da validação estéreo.
    """
    if config is None:
        config = ChessboardConfig()

    # Validação de compatibilidade dimensional
    if left_image is None or right_image is None:
        return StereoCornerResult(
            pair_id=pair_id,
            left=CornerDetectionResult(found=False),
            right=CornerDetectionResult(found=False),
            is_valid=False,
            rejection_reason="Uma ou ambas as imagens do par são nulas.",
        )

    if left_image.shape[:2] != right_image.shape[:2]:
        return StereoCornerResult(
            pair_id=pair_id,
            left=CornerDetectionResult(found=False),
            right=CornerDetectionResult(found=False),
            is_valid=False,
            rejection_reason=(
                f"Resoluções incompatíveis: esquerda={left_image.shape[:2]}, "
                f"direita={right_image.shape[:2]}."
            ),
        )

    res_left = detect_corners(left_image, config=config, prefer_sb=prefer_sb, annotate=annotate)
    res_right = detect_corners(right_image, config=config, prefer_sb=prefer_sb, annotate=annotate)

    if not res_left.found or not res_right.found:
        reason_parts = []
        if not res_left.found:
            reason_parts.append("câmera esquerda não detectou o padrão")
        if not res_right.found:
            reason_parts.append("câmera direita não detectou o padrão")
        return StereoCornerResult(
            pair_id=pair_id,
            left=res_left,
            right=res_right,
            is_valid=False,
            rejection_reason=" e ".join(reason_parts).capitalize() + ".",
        )

    # Garantir correspondência de ordenação dos cantos
    corners_l, corners_r, consistent, reason = ensure_corner_ordering_consistency(
        res_left.corners, res_right.corners, config
    )

    if not consistent:
        return StereoCornerResult(
            pair_id=pair_id,
            left=res_left,
            right=res_right,
            is_valid=False,
            rejection_reason=f"Correspondência de ordenação rejeitada: {reason}",
        )

    # Atualiza cantos corrigidos
    res_left.corners = corners_l
    res_right.corners = corners_r

    # Atualiza anotação direita caso tenha sido reordenada
    if annotate and res_right.annotated_image is not None:
        base_r = right_image.copy()
        cv2.drawChessboardCorners(base_r, config.pattern_size, corners_r, True)
        res_right.annotated_image = base_r

    return StereoCornerResult(
        pair_id=pair_id,
        left=res_left,
        right=res_right,
        is_valid=True,
        rejection_reason=None,
    )


def check_pose_similarity(
    new_corners: np.ndarray,
    existing_corners_list: List[np.ndarray],
    threshold_px: float = 20.0,
) -> Optional[int]:
    """Identifica se uma nova pose é excessivamente semelhante a alguma já salva.

    Calcula a distância euclidiana média entre os cantos correspondentes. Se a
    distância mínima em relação a algum par existente for inferior a threshold_px,
    sinaliza a captura para aviso de baixa diversidade.

    Args:
        new_corners: Cantos da nova captura com shape (N, 1, 2) ou (N, 2).
        existing_corners_list: Lista de cantos de capturas previamente registradas.
        threshold_px: Limiar de proximidade média em pixels (padrão 20.0 px).

    Returns:
        Optional[int]: Índice da captura similar mais próxima, ou None se diversificada.
    """
    if not existing_corners_list:
        return None

    pts_new = new_corners.reshape(-1, 2)
    for idx, existing in enumerate(existing_corners_list):
        pts_exist = existing.reshape(-1, 2)
        if len(pts_new) != len(pts_exist):
            continue
        dist_mean = float(np.mean(np.linalg.norm(pts_new - pts_exist, axis=1)))
        if dist_mean < threshold_px:
            return idx

    return None


# ============================================================================
# Algoritmos de Calibração
# ============================================================================


def calibrate_single_camera(
    object_points: List[np.ndarray],
    image_points: List[np.ndarray],
    image_size: Tuple[int, int],
    camera_id: str = "camera",
) -> CameraCalibrationResult:
    """Executa a calibração monocular de uma câmera pelo método de Zhang (OpenCV).

    Calcula a matriz intrínseca K, os coeficientes de distorção (D) e o erro
    de reprojeção individual para cada imagem do conjunto.

    Args:
        object_points: Lista de arrays 3D (shape (N, 3), float32) em metros.
        image_points: Lista de arrays 2D (shape (N, 1, 2), float32) em pixels.
        image_size: Resolução da imagem (largura, altura).
        camera_id: Nome identificador da câmera ('left' ou 'right').

    Returns:
        CameraCalibrationResult: Estrutura completa de parâmetros intrínsecos e erros.

    Raises:
        CalibrationError: Se o OpenCV falhar no cálculo dos parâmetros.
    """
    if len(object_points) < 3:
        raise InsufficientPairsError(
            f"São necessárias no mínimo 3 poses para calibração da câmera {camera_id} "
            f"(fornecidas: {len(object_points)})."
        )

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    try:
        ret_rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
            objectPoints=object_points,
            imagePoints=image_points,
            imageSize=image_size,
            cameraMatrix=None,
            distCoeffs=None,
            criteria=criteria,
        )
    except Exception as exc:
        raise CalibrationError(f"Falha ao calibrar câmera {camera_id}: {exc}") from exc

    # Cálculo do erro de reprojeção individual por imagem
    per_view_errors: List[float] = []
    total_error = 0.0
    total_points = 0

    for i in range(len(object_points)):
        proj_pts, _ = cv2.projectPoints(object_points[i], rvecs[i], tvecs[i], K, D)
        pts_actual = image_points[i].reshape(-1, 2)
        pts_proj = proj_pts.reshape(-1, 2)
        err_sq = np.sum((pts_actual - pts_proj) ** 2)
        rms_i = float(np.sqrt(err_sq / len(pts_actual)))
        per_view_errors.append(rms_i)

        total_error += float(np.sum(np.linalg.norm(pts_actual - pts_proj, axis=1)))
        total_points += len(pts_actual)

    mean_reproj = float(total_error / total_points) if total_points > 0 else 0.0

    return CameraCalibrationResult(
        camera_id=camera_id,
        rms=float(ret_rms),
        camera_matrix=K,
        dist_coeffs=D,
        rvecs=list(rvecs),
        tvecs=list(tvecs),
        per_view_reprojection_errors=per_view_errors,
        mean_reprojection_error=mean_reproj,
    )


def compute_epipolar_errors(
    image_points_left: List[np.ndarray],
    image_points_right: List[np.ndarray],
    F: np.ndarray,
) -> Tuple[float, List[float]]:
    """Calcula a distância média dos pontos às linhas epipolares correspondentes.

    Para cada ponto x_l na imagem esquerda e x_r na imagem direita, avalia:
        - Distância de x_r à linha epipolar l_r = F * x_l
        - Distância de x_l à linha epipolar l_l = F^T * x_r

    Args:
        image_points_left: Lista de arrays com cantos detectados na esquerda.
        image_points_right: Lista de arrays com cantos correspondentes na direita.
        F: Matriz fundamental 3x3 estimada.

    Returns:
        Tupla (erro_epipolar_global_medio, lista_de_erros_por_par) em pixels.
    """
    per_view_errors: List[float] = []
    all_distances: List[float] = []

    for pts_l, pts_r in zip(image_points_left, image_points_right):
        pts_l_2d = pts_l.reshape(-1, 2)
        pts_r_2d = pts_r.reshape(-1, 2)
        n_pts = len(pts_l_2d)

        # Linhas epipolares na imagem direita: l_r = F * x_l
        lines_r = cv2.computeCorrespondEpilines(pts_l.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
        # Linhas epipolares na imagem esquerda: l_l = F^T * x_r
        lines_l = cv2.computeCorrespondEpilines(pts_r.reshape(-1, 1, 2), 2, F).reshape(-1, 3)

        # Distância ponto-linha: |a*x + b*y + c| / sqrt(a^2 + b^2)
        # Na imagem direita:
        denom_r = np.sqrt(lines_r[:, 0] ** 2 + lines_r[:, 1] ** 2)
        denom_r = np.where(denom_r == 0, 1e-8, denom_r)
        dist_r = np.abs(lines_r[:, 0] * pts_r_2d[:, 0] + lines_r[:, 1] * pts_r_2d[:, 1] + lines_r[:, 2]) / denom_r

        # Na imagem esquerda:
        denom_l = np.sqrt(lines_l[:, 0] ** 2 + lines_l[:, 1] ** 2)
        denom_l = np.where(denom_l == 0, 1e-8, denom_l)
        dist_l = np.abs(lines_l[:, 0] * pts_l_2d[:, 0] + lines_l[:, 1] * pts_l_2d[:, 1] + lines_l[:, 2]) / denom_l

        view_mean = float(np.mean((dist_r + dist_l) / 2.0))
        per_view_errors.append(view_mean)
        all_distances.extend(((dist_r + dist_l) / 2.0).tolist())

    global_mean = float(np.mean(all_distances)) if all_distances else 0.0
    return global_mean, per_view_errors


def calibrate_stereo_system(
    object_points: List[np.ndarray],
    image_points_left: List[np.ndarray],
    image_points_right: List[np.ndarray],
    image_size: Tuple[int, int],
    chessboard_config: Optional[ChessboardConfig] = None,
    pair_ids: Optional[List[str]] = None,
    fix_intrinsic: bool = True,
) -> StereoCalibrationResult:
    """Executa a calibração completa individual e estéreo das duas câmeras.

    Fluxo:
    1. Calibra a câmera esquerda individualmente com cv2.calibrateCamera.
    2. Calibra a câmera direita individualmente com cv2.calibrateCamera.
    3. Executa cv2.stereoCalibrate aproveitando os intrínsecos estimados
       (CALIB_FIX_INTRINSIC por padrão).
    4. Calcula métricas físicas de baseline (norma de T em m e cm).
    5. Avalia os erros epipolares e de reprojeção para diagnóstico de qualidade.

    Args:
        object_points: Lista de coordenadas físicas 3D (shape (N, 3), metros).
        image_points_left: Lista de cantos 2D na câmera esquerda.
        image_points_right: Lista de cantos 2D na câmera direita.
        image_size: Resolução original (largura, altura) em pixels.
        chessboard_config: Configuração física do tabuleiro de xadrez.
        pair_ids: Identificadores correspondentes dos pares de imagens.
        fix_intrinsic: Se True, fixa os intrínsecos durante a calibração estéreo.

    Returns:
        StereoCalibrationResult: Resultado completo consolidado.

    Raises:
        InsufficientPairsError: Se houver menos de 3 pares.
        CalibrationError: Se a rotina do OpenCV falhar.
    """
    if len(object_points) < 3:
        raise InsufficientPairsError(
            f"São necessários no mínimo 3 pares para calibração estéreo (recebidos: {len(object_points)}). "
            "Recomenda-se uma amostragem de 15 a 30 pares cobrindo várias orientações."
        )

    if chessboard_config is None:
        chessboard_config = ChessboardConfig()

    if pair_ids is None:
        pair_ids = [f"pair_{i:03d}" for i in range(len(object_points))]

    # 1. Calibração individual esquerda
    logger.info("Executando calibração individual da Câmera Esquerda...")
    left_calib = calibrate_single_camera(
        object_points, image_points_left, image_size, camera_id="left"
    )

    # 2. Calibração individual direita
    logger.info("Executando calibração individual da Câmera Direita...")
    right_calib = calibrate_single_camera(
        object_points, image_points_right, image_size, camera_id="right"
    )

    # 3. Calibração estéreo
    logger.info("Executando cv2.stereoCalibrate com pose relativa...")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    flags = 0
    if fix_intrinsic:
        flags |= cv2.CALIB_FIX_INTRINSIC

    try:
        (
            ret_stereo_rms,
            K_left_opt,
            D_left_opt,
            K_right_opt,
            D_right_opt,
            R,
            T,
            E,
            F,
        ) = cv2.stereoCalibrate(
            objectPoints=object_points,
            imagePoints1=image_points_left,
            imagePoints2=image_points_right,
            cameraMatrix1=left_calib.camera_matrix,
            distCoeffs1=left_calib.dist_coeffs,
            cameraMatrix2=right_calib.camera_matrix,
            distCoeffs2=right_calib.dist_coeffs,
            imageSize=image_size,
            criteria=criteria,
            flags=flags,
        )
    except Exception as exc:
        raise CalibrationError(f"Falha na calibração estéreo: {exc}") from exc

    # Atualiza matrizes caso não tenham sido fixadas
    if not fix_intrinsic:
        left_calib.camera_matrix = K_left_opt
        left_calib.dist_coeffs = D_left_opt
        right_calib.camera_matrix = K_right_opt
        right_calib.dist_coeffs = D_right_opt

    # 4. Cálculo da Baseline física
    baseline_meters = float(np.linalg.norm(T))
    baseline_cm = baseline_meters * 100.0

    # 5. Cálculo dos erros epipolares
    mean_epi, per_view_epi = compute_epipolar_errors(
        image_points_left, image_points_right, F
    )

    logger.info(
        "Calibração estéreo concluída com sucesso: RMS=%.4f px, Baseline=%.2f cm, Erro Epipolar=%.4f px",
        ret_stereo_rms,
        baseline_cm,
        mean_epi,
    )

    return StereoCalibrationResult(
        left_camera=left_calib,
        right_camera=right_calib,
        R=R,
        T=T,
        E=E,
        F=F,
        stereo_rms=float(ret_stereo_rms),
        baseline_meters=baseline_meters,
        baseline_cm=baseline_cm,
        mean_epipolar_error=mean_epi,
        per_view_epipolar_errors=per_view_epi,
        image_size=image_size,
        chessboard_config=chessboard_config,
        num_pairs=len(object_points),
        pair_ids=pair_ids,
    )


# ============================================================================
# Gerenciamento de Arquivos do Dataset de Calibração
# ============================================================================


def save_calibration_pair_to_disk(
    pair: StereoPair,
    directory: Union[str, Path] = "data/calibration/pairs",
    prefix: str = "calib",
) -> Tuple[Path, Path, str]:
    """Salva um par estéreo aprovado no diretório de calibração.

    Args:
        pair: Instância de StereoPair contendo os frames esquerdo e direito.
        directory: Diretório de destino exclusivo de calibração.
        prefix: Prefixo dos arquivos gerados.

    Returns:
        Tupla (path_left, path_right, pair_id).

    Raises:
        CalibrationError: Se a gravação dos arquivos falhar.
    """
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp_str = datetime.fromtimestamp(pair.timestamp).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    pair_id = f"{prefix}_{timestamp_str}"

    left_path = target_dir / f"{pair_id}_left.png"
    right_path = target_dir / f"{pair_id}_right.png"

    ok_l = cv2.imwrite(str(left_path), pair.left)
    ok_r = cv2.imwrite(str(right_path), pair.right)

    if not ok_l or not ok_r:
        raise CalibrationError(f"Falha ao gravar par de calibração no disco: {pair_id}")

    logger.info("Par de calibração salvo: %s", pair_id)
    return left_path, right_path, pair_id


def list_saved_calibration_pairs(
    directory: Union[str, Path] = "data/calibration/pairs",
) -> List[Dict[str, Any]]:
    """Lista todos os pares de calibração salvos em disco.

    Retorna uma lista ordenada com metadados de cada par:
    - pair_id: identificador base comum
    - left_path: Path do arquivo esquerdo
    - right_path: Path do arquivo direito
    - timestamp: data/hora estimada ou da modificação do arquivo

    Args:
        directory: Diretório contendo os pares salvos.

    Returns:
        List[Dict[str, Any]]: Lista de pares encontrados.
    """
    target_dir = Path(directory)
    if not target_dir.exists():
        return []

    left_files = sorted(target_dir.glob("*_left.png"))
    pairs: List[Dict[str, Any]] = []

    for l_path in left_files:
        base_name = l_path.stem[:-5]  # remove '_left'
        r_path = target_dir / f"{base_name}_right.png"
        if r_path.exists():
            stat = l_path.stat()
            pairs.append({
                "pair_id": base_name,
                "left_path": l_path,
                "right_path": r_path,
                "modified_time": stat.st_mtime,
            })

    return pairs


def delete_saved_calibration_pair(
    pair_id: str,
    directory: Union[str, Path] = "data/calibration/pairs",
) -> bool:
    """Exclui com segurança um par de calibração específico do disco.

    Args:
        pair_id: Identificador do par a ser removido.
        directory: Diretório onde o par está armazenado.

    Returns:
        bool: True se ambos os arquivos foram removidos com sucesso.
    """
    target_dir = Path(directory)
    left_path = target_dir / f"{pair_id}_left.png"
    right_path = target_dir / f"{pair_id}_right.png"

    removed_l = False
    removed_r = False

    if left_path.exists():
        left_path.unlink()
        removed_l = True
    if right_path.exists():
        right_path.unlink()
        removed_r = True

    return removed_l or removed_r
