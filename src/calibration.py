"""Módulo de calibração geométrica individual e estéreo do PackMeasure.

Fornece detecção de cantos de tabuleiro de xadrez (com findChessboardCornersSB
e fallback subpixel), estimativa dos parâmetros intrínsecos de cada câmera via
método de Zhang, calibração estéreo da pose relativa (R, T, E, F) com
CALIB_FIX_INTRINSIC ou otimização conjunta, cálculo de métricas de qualidade
(RMS de reprojeção, baseline física, erros epipolares simétricos desdistorcidos,
outliers) e persistência padronizada em arquivos .npz sem uso de pickle.

Convenção de Coordenadas Estéreo:
    A transformação estéreo segue o padrão OpenCV:
        P_right = R * P_left + T
    onde:
        - P_left: coordenadas 3D de um ponto no referencial da câmera esquerda (metros).
        - P_right: coordenadas 3D do mesmo ponto no referencial da câmera direita (metros).
        - R: matriz ortogonal de rotação 3x3 da câmera esquerda para a direita.
        - T: vetor de translação 3x1 (metros) que representa a posição da origem
             da câmera esquerda expressa no referencial da câmera direita.
        - Baseline: norma euclidiana ||T|| (metros).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.capture import PackMeasureError, StereoPair

logger = logging.getLogger(__name__)

# Versões do esquema de persistência
CALIBRATION_STORAGE_VERSION = "3.0"
LEGACY_STORAGE_VERSION = "1.0"
INTRINSICS_STORAGE_VERSION = "1.0"

# Origem dos parâmetros intrínsecos na calibração estéreo
INTRINSICS_SOURCE_INDEPENDENT = "independent"
INTRINSICS_SOURCE_FROM_STEREO = "from_stereo_pairs"
VALID_CAMERA_IDS = ("left", "right")
INTRINSICS_STD_LABELS = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3")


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
class IntrinsicsCalibration:
    """Resultado persistível da calibração intrínseca monocular independente.

    Armazena os parâmetros intrínsecos estimados para uma câmera individual
    ('left' ou 'right'), métricas de ajuste e de generalização em conjunto
    holdout (via solvePnP com K/D fixos), cobertura espacial dos cantos e
    diagnósticos de condicionamento geométrico.

    Attributes:
        camera_id: Identificador da câmera ('left' ou 'right').
        device_description: Descrição livre do dispositivo físico/virtual.
        image_size: Resolução da imagem (largura, altura) em pixels.
        K: Matriz intrínseca 3x3 (float64).
        D: Coeficientes de distorção (float64).
        rms: Erro RMS global de reprojeção no conjunto de ajuste (pixels).
        per_view_errors: Erro RMS de reprojeção por imagem do conjunto de ajuste.
        image_ids: Identificadores das imagens usadas no ajuste.
        holdout_image_ids: Identificadores das imagens reservadas para holdout.
        holdout_rms: Erro RMS de reprojeção no holdout via solvePnP com K/D fixos,
            ou None se não houver conjunto holdout.
        holdout_per_view_errors: Erro RMS de reprojeção por imagem do holdout.
        chessboard_config: Configuração física do tabuleiro (colunas, linhas,
            tamanho do quadrado em metros).
        focus_note: Nota livre sobre o estado do foco na captura.
        coverage_pct: Percentual (0 a 100) de células da grade com ao menos
            um canto detectado no conjunto de ajuste.
        created_at: Data e hora da calibração no formato ISO 8601 com fuso.
        storage_version: Versão do esquema de persistência intrínseca.
        coverage_grid: Dimensões (colunas, linhas) da grade de cobertura.
        coverage_cell_counts: Matriz (linhas, colunas) com contagem de cantos por célula.
        principal_point_offset_px: Deslocamento (cx - w/2, cy - h/2) em pixels.
        principal_point_offset_norm_px: Norma euclidiana do deslocamento do ponto principal.
        fx_fy_ratio: Razão fx / fy das distâncias focais estimadas.
        std_deviations_intrinsics: Desvios padrão dos parâmetros intrínsecos retornados
            por cv2.calibrateCameraExtended (quando disponível).
        discarded_no_detection: IDs de imagens descartadas por falha de detecção ou leitura.
        discarded_duplicates: Lista de dicionários descrevendo poses quase duplicadas
            descartadas ('image_id', 'similar_to', 'mean_dist_px').
        seed: Semente aleatória usada na separação do holdout.
        holdout_fraction: Fração de holdout solicitada.
        similarity_threshold_px: Limiar em pixels usado no filtro de duplicatas.
        source_path: Caminho do arquivo .npz quando carregado ou salvo em disco.
    """

    camera_id: str
    device_description: str
    image_size: Tuple[int, int]
    K: np.ndarray
    D: np.ndarray
    rms: float
    per_view_errors: List[float]
    image_ids: List[str]
    holdout_image_ids: List[str]
    holdout_rms: Optional[float]
    holdout_per_view_errors: List[float]
    chessboard_config: ChessboardConfig
    focus_note: str = ""
    coverage_pct: float = 0.0
    created_at: str = field(
        default_factory=lambda: datetime.now().astimezone().isoformat()
    )
    storage_version: str = INTRINSICS_STORAGE_VERSION
    coverage_grid: Tuple[int, int] = (8, 6)
    coverage_cell_counts: Optional[np.ndarray] = None
    principal_point_offset_px: Tuple[float, float] = (0.0, 0.0)
    principal_point_offset_norm_px: float = 0.0
    fx_fy_ratio: float = 1.0
    std_deviations_intrinsics: Optional[np.ndarray] = None
    discarded_no_detection: List[str] = field(default_factory=list)
    discarded_duplicates: List[Dict[str, Any]] = field(default_factory=list)
    seed: Optional[int] = None
    holdout_fraction: float = 0.0
    similarity_threshold_px: float = 20.0
    source_path: Optional[str] = None

    def get_worst_views(self, top_k: int = 5, split: str = "train") -> List[Dict[str, Any]]:
        """Retorna as imagens com maior erro RMS de reprojeção ordenadas de forma decrescente."""
        if split == "holdout":
            ids = self.holdout_image_ids
            errs = self.holdout_per_view_errors
        else:
            ids = self.image_ids
            errs = self.per_view_errors

        pairs = [
            {"image_id": img_id, "rms_px": float(err), "split": split}
            for img_id, err in zip(ids, errs)
            if np.isfinite(err)
        ]
        pairs.sort(key=lambda item: item["rms_px"], reverse=True)
        return pairs[: max(0, int(top_k))]

    def get_std_deviations_dict(self) -> Optional[Dict[str, float]]:
        """Mapeia std_deviations_intrinsics para um dicionário nomeado (fx, fy, cx, cy, k1..k3)."""
        if self.std_deviations_intrinsics is None:
            return None
        flat = np.asarray(self.std_deviations_intrinsics, dtype=np.float64).ravel()
        out: Dict[str, float] = {}
        for idx, label in enumerate(INTRINSICS_STD_LABELS):
            if idx < len(flat) and np.isfinite(flat[idx]):
                out[label] = float(flat[idx])
        return out

    def to_diagnostics_dict(self, top_k_worst: int = 5) -> Dict[str, Any]:
        """Consolida parâmetros, métricas e diagnósticos em dicionário serializável em JSON."""
        fx = float(self.K[0, 0])
        fy = float(self.K[1, 1])
        cx = float(self.K[0, 2])
        cy = float(self.K[1, 2])
        return {
            "camera_id": self.camera_id,
            "device_description": self.device_description,
            "focus_note": self.focus_note,
            "created_at": self.created_at,
            "storage_version": self.storage_version,
            "source_path": self.source_path,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "chessboard_config": {
                "columns": int(self.chessboard_config.columns),
                "rows": int(self.chessboard_config.rows),
                "square_size_x_m": float(self.chessboard_config.square_size_x),
                "square_size_y_m": float(self.chessboard_config.square_size_y),
            },
            "intrinsics": {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "fx_fy_ratio": float(self.fx_fy_ratio),
                "K": self.K.astype(np.float64).tolist(),
                "D": self.D.astype(np.float64).ravel().tolist(),
            },
            "principal_point_diagnostics": {
                "image_center_px": [self.image_size[0] / 2.0, self.image_size[1] / 2.0],
                "offset_px": [
                    float(self.principal_point_offset_px[0]),
                    float(self.principal_point_offset_px[1]),
                ],
                "offset_norm_px": float(self.principal_point_offset_norm_px),
            },
            "std_deviations_intrinsics": self.get_std_deviations_dict(),
            "metrics": {
                "train_count": len(self.image_ids),
                "train_rms_px": float(self.rms),
                "train_mean_view_rms_px": float(np.mean(self.per_view_errors)) if self.per_view_errors else 0.0,
                "train_max_view_rms_px": float(np.max(self.per_view_errors)) if self.per_view_errors else 0.0,
                "holdout_count": len(self.holdout_image_ids),
                "holdout_rms_px": float(self.holdout_rms) if self.holdout_rms is not None else None,
                "holdout_max_view_rms_px": (
                    float(np.nanmax(self.holdout_per_view_errors))
                    if self.holdout_per_view_errors
                    else None
                ),
                "coverage_pct": float(self.coverage_pct),
                "coverage_grid": [int(self.coverage_grid[0]), int(self.coverage_grid[1])],
            },
            "sampling": {
                "seed": self.seed,
                "holdout_fraction": float(self.holdout_fraction),
                "similarity_threshold_px": float(self.similarity_threshold_px),
                "discarded_no_detection_count": len(self.discarded_no_detection),
                "discarded_no_detection": list(self.discarded_no_detection),
                "discarded_duplicates_count": len(self.discarded_duplicates),
                "discarded_duplicates": list(self.discarded_duplicates),
            },
            "train_views": [
                {"image_id": img_id, "rms_px": float(err)}
                for img_id, err in zip(self.image_ids, self.per_view_errors)
            ],
            "holdout_views": [
                {"image_id": img_id, "rms_px": float(err)}
                for img_id, err in zip(self.holdout_image_ids, self.holdout_per_view_errors)
            ],
            "worst_train_views": self.get_worst_views(top_k=top_k_worst, split="train"),
            "worst_holdout_views": self.get_worst_views(top_k=top_k_worst, split="holdout"),
        }

    def save(self, filepath: Union[str, Path]) -> Path:
        """Serializa os parâmetros intrínsecos em formato .npz estritamente sem pickle."""
        dest = Path(filepath)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if self.camera_id not in VALID_CAMERA_IDS:
            raise CalibrationPersistenceError(
                f"camera_id inválido para salvamento: {self.camera_id!r} (esperado 'left' ou 'right')."
            )

        try:
            dup_ids = np.array(
                [str(item.get("image_id", "")) for item in self.discarded_duplicates],
                dtype=np.str_,
            )
            dup_sim = np.array(
                [str(item.get("similar_to", "")) for item in self.discarded_duplicates],
                dtype=np.str_,
            )
            dup_dist = np.array(
                [float(item.get("mean_dist_px", np.nan)) for item in self.discarded_duplicates],
                dtype=np.float64,
            )

            has_std = self.std_deviations_intrinsics is not None
            std_arr = (
                np.asarray(self.std_deviations_intrinsics, dtype=np.float64).ravel()
                if has_std
                else np.array([], dtype=np.float64)
            )
            has_cov_counts = self.coverage_cell_counts is not None
            cov_counts_arr = (
                np.asarray(self.coverage_cell_counts, dtype=np.int32)
                if has_cov_counts
                else np.zeros((0, 0), dtype=np.int32)
            )

            np.savez_compressed(
                str(dest),
                artifact_type="intrinsics_calibration",
                storage_version=str(self.storage_version),
                camera_id=str(self.camera_id),
                device_description=str(self.device_description),
                focus_note=str(self.focus_note),
                created_at=str(self.created_at),
                image_size=np.array(self.image_size, dtype=np.int32),
                chessboard_columns=int(self.chessboard_config.columns),
                chessboard_rows=int(self.chessboard_config.rows),
                square_size_x=float(self.chessboard_config.square_size_x),
                square_size_y=float(self.chessboard_config.square_size_y),
                K=np.asarray(self.K, dtype=np.float64),
                D=np.asarray(self.D, dtype=np.float64),
                rms=float(self.rms),
                per_view_errors=np.array(self.per_view_errors, dtype=np.float64),
                image_ids=np.array(self.image_ids, dtype=np.str_),
                holdout_image_ids=np.array(self.holdout_image_ids, dtype=np.str_),
                holdout_rms=float(self.holdout_rms) if self.holdout_rms is not None else np.nan,
                holdout_per_view_errors=np.array(self.holdout_per_view_errors, dtype=np.float64),
                coverage_pct=float(self.coverage_pct),
                coverage_grid=np.array(self.coverage_grid, dtype=np.int32),
                has_coverage_cell_counts=bool(has_cov_counts),
                coverage_cell_counts=cov_counts_arr,
                principal_point_offset_px=np.array(self.principal_point_offset_px, dtype=np.float64),
                principal_point_offset_norm_px=float(self.principal_point_offset_norm_px),
                fx_fy_ratio=float(self.fx_fy_ratio),
                has_std_deviations=bool(has_std),
                std_deviations_intrinsics=std_arr,
                discarded_no_detection=np.array(self.discarded_no_detection, dtype=np.str_),
                discarded_duplicate_ids=dup_ids,
                discarded_duplicate_similar_to=dup_sim,
                discarded_duplicate_dist_px=dup_dist,
                has_seed=bool(self.seed is not None),
                seed=int(self.seed) if self.seed is not None else -1,
                holdout_fraction=float(self.holdout_fraction),
                similarity_threshold_px=float(self.similarity_threshold_px),
            )
            resolved = dest.resolve()
            self.source_path = str(resolved)
            logger.info(
                "Calibração intrínseca (%s) salva com sucesso em %s (storage_version=%s)",
                self.camera_id,
                resolved,
                self.storage_version,
            )
            return resolved
        except Exception as exc:
            if isinstance(exc, CalibrationPersistenceError):
                raise
            raise CalibrationPersistenceError(
                f"Falha ao salvar calibração intrínseca em {dest}: {exc}"
            ) from exc

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> IntrinsicsCalibration:
        """Carrega e valida parâmetros intrínsecos salvos em .npz (allow_pickle=False)."""
        source = Path(filepath)
        if not source.exists():
            raise CalibrationPersistenceError(
                f"Arquivo de calibração intrínseca não encontrado: {source}"
            )

        try:
            with np.load(str(source), allow_pickle=False) as raw_data:
                data = dict(raw_data)
        except Exception as exc:
            raise CalibrationPersistenceError(
                f"Falha ao carregar arquivo de intrínsecos {source} (allow_pickle=False): {exc}"
            ) from exc

        try:
            required_keys = [
                "camera_id",
                "image_size",
                "K",
                "D",
                "rms",
                "chessboard_columns",
                "chessboard_rows",
                "square_size_x",
                "square_size_y",
            ]
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise CalibrationPersistenceError(
                    f"Arquivo de intrínsecos {source.name} incompleto, chaves faltantes: {missing}"
                )

            camera_id = str(data["camera_id"])
            if camera_id not in VALID_CAMERA_IDS:
                raise CalibrationPersistenceError(
                    f"camera_id inválido em {source.name}: {camera_id!r} (esperado 'left' ou 'right')."
                )

            K = data["K"].astype(np.float64)
            D = data["D"].astype(np.float64)
            rms = float(data["rms"])

            if not np.all(np.isfinite(K)) or not np.all(np.isfinite(D)) or not np.isfinite(rms):
                raise CalibrationPersistenceError(
                    f"Parâmetros K, D ou rms em {source.name} contêm valores não finitos."
                )

            if K.shape != (3, 3):
                raise CalibrationPersistenceError(
                    f"Matriz K em {source.name} possui shape {K.shape}, esperado (3, 3)."
                )
            if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
                raise CalibrationPersistenceError(
                    f"Distâncias focais inválidas em {source.name}: fx={K[0, 0]}, fy={K[1, 1]}."
                )

            img_size_arr = data["image_size"]
            if len(img_size_arr) != 2 or img_size_arr[0] <= 0 or img_size_arr[1] <= 0:
                raise CalibrationPersistenceError(
                    f"Resolução de imagem inválida em {source.name}: {img_size_arr}"
                )
            image_size = (int(img_size_arr[0]), int(img_size_arr[1]))

            cols = int(data["chessboard_columns"])
            rows = int(data["chessboard_rows"])
            sq_x = float(data["square_size_x"])
            sq_y = float(data["square_size_y"])
            if cols < 3 or rows < 3 or sq_x <= 0.0 or sq_y <= 0.0:
                raise CalibrationPersistenceError(
                    f"Configuração do tabuleiro inválida em {source.name}: "
                    f"cols={cols}, rows={rows}, sq_x={sq_x}, sq_y={sq_y}"
                )
            cfg = ChessboardConfig(
                columns=cols,
                rows=rows,
                square_size_x=sq_x,
                square_size_y=sq_y,
            )

            holdout_rms_raw = float(data.get("holdout_rms", np.nan))
            holdout_rms = holdout_rms_raw if np.isfinite(holdout_rms_raw) else None

            image_ids = [str(x) for x in data.get("image_ids", np.array([], dtype=np.str_)).tolist()]
            holdout_image_ids = [
                str(x) for x in data.get("holdout_image_ids", np.array([], dtype=np.str_)).tolist()
            ]
            per_view_errors = [
                float(x) for x in data.get("per_view_errors", np.array([], dtype=np.float64)).tolist()
            ]
            holdout_per_view_errors = [
                float(x)
                for x in data.get("holdout_per_view_errors", np.array([], dtype=np.float64)).tolist()
            ]

            cov_grid_raw = data.get("coverage_grid", np.array([8, 6], dtype=np.int32))
            coverage_grid = (int(cov_grid_raw[0]), int(cov_grid_raw[1]))

            has_cov_counts = bool(data.get("has_coverage_cell_counts", False))
            cov_counts = (
                data["coverage_cell_counts"].astype(np.int32)
                if has_cov_counts and "coverage_cell_counts" in data and data["coverage_cell_counts"].size > 0
                else None
            )

            if "principal_point_offset_px" in data:
                pp_off = data["principal_point_offset_px"].astype(np.float64).ravel()
                pp_offset = (float(pp_off[0]), float(pp_off[1]))
            else:
                pp_offset = (float(K[0, 2] - image_size[0] / 2.0), float(K[1, 2] - image_size[1] / 2.0))

            pp_norm = float(
                data.get("principal_point_offset_norm_px", float(np.hypot(pp_offset[0], pp_offset[1])))
            )
            fx_fy_ratio = float(data.get("fx_fy_ratio", float(K[0, 0] / K[1, 1])))

            has_std = bool(data.get("has_std_deviations", False))
            std_dev = (
                data["std_deviations_intrinsics"].astype(np.float64)
                if has_std and "std_deviations_intrinsics" in data and data["std_deviations_intrinsics"].size > 0
                else None
            )

            discarded_no_det = [
                str(x)
                for x in data.get("discarded_no_detection", np.array([], dtype=np.str_)).tolist()
            ]
            dup_ids = [
                str(x)
                for x in data.get("discarded_duplicate_ids", np.array([], dtype=np.str_)).tolist()
            ]
            dup_sim = [
                str(x)
                for x in data.get("discarded_duplicate_similar_to", np.array([], dtype=np.str_)).tolist()
            ]
            dup_dist = [
                float(x)
                for x in data.get("discarded_duplicate_dist_px", np.array([], dtype=np.float64)).tolist()
            ]
            discarded_duplicates = [
                {"image_id": d_id, "similar_to": d_sim, "mean_dist_px": d_dist}
                for d_id, d_sim, d_dist in zip(dup_ids, dup_sim, dup_dist)
            ]

            has_seed = bool(data.get("has_seed", False))
            seed = int(data["seed"]) if has_seed and "seed" in data else None

            return cls(
                camera_id=camera_id,
                device_description=str(data.get("device_description", "")),
                image_size=image_size,
                K=K,
                D=D,
                rms=rms,
                per_view_errors=per_view_errors,
                image_ids=image_ids,
                holdout_image_ids=holdout_image_ids,
                holdout_rms=holdout_rms,
                holdout_per_view_errors=holdout_per_view_errors,
                chessboard_config=cfg,
                focus_note=str(data.get("focus_note", "")),
                coverage_pct=float(data.get("coverage_pct", 0.0)),
                created_at=str(data.get("created_at", "")),
                storage_version=str(data.get("storage_version", INTRINSICS_STORAGE_VERSION)),
                coverage_grid=coverage_grid,
                coverage_cell_counts=cov_counts,
                principal_point_offset_px=pp_offset,
                principal_point_offset_norm_px=pp_norm,
                fx_fy_ratio=fx_fy_ratio,
                std_deviations_intrinsics=std_dev,
                discarded_no_detection=discarded_no_det,
                discarded_duplicates=discarded_duplicates,
                seed=seed,
                holdout_fraction=float(data.get("holdout_fraction", 0.0)),
                similarity_threshold_px=float(data.get("similarity_threshold_px", 20.0)),
                source_path=str(source.resolve()),
            )
        except Exception as exc:
            if isinstance(exc, CalibrationPersistenceError):
                raise
            raise CalibrationPersistenceError(
                f"Falha ao decodificar arquivo de intrínsecos {source}: {exc}"
            ) from exc


@dataclass
class StereoCalibrationResult:
    """Resultado completo da calibração intrínseca e extrínseca do par estéreo.

    Attributes:
        left_camera: Resultados intrínsecos da câmera esquerda.
        right_camera: Resultados intrínsecos da câmera direita.
        R: Matriz de rotação relativa da câmera esquerda para a direita (3x3).
        T: Vetor de translação da câmera esquerda para a direita em metros (3x1).
           Representa a posição da origem esquerda expressa no referencial direito.
        E: Matriz essencial (3x3).
        F: Matriz fundamental (3x3).
        stereo_rms: Erro RMS global da calibração estéreo (pixels).
        baseline_meters: Distância física entre as câmeras ||T|| em metros.
        baseline_cm: Distância física entre as câmeras ||T|| em centímetros.
        mean_epipolar_error: Erro médio de distância ponto-linha epipolar corrigido (pixels).
        median_epipolar_error: Mediana do erro epipolar corrigido (pixels).
        p95_epipolar_error: Percentil 95 do erro epipolar corrigido (pixels).
        max_epipolar_error: Erro epipolar máximo corrigido (pixels).
        per_view_epipolar_errors: Erro epipolar médio por par de imagens (pixels).
        epipolar_method: Método de cálculo do erro epipolar ('undistorted_pinhole' ou 'legacy_distorted').
        image_size: Resolução original (largura, altura) em pixels.
        chessboard_config: Configuração do tabuleiro utilizada.
        num_pairs: Quantidade de pares válidos utilizados.
        pair_ids: Identificadores dos pares utilizados.
        reoptimized_intrinsics: Se True, os intrínsecos foram reotimizados na calibração estéreo.
        initial_left_rms: RMS monocular original da câmera esquerda antes de reotimizar.
        initial_right_rms: RMS monocular original da câmera direita antes de reotimizar.
        calibration_date: Data e hora da calibração no formato ISO.
        storage_version: Versão do esquema de armazenamento de dados.
        intrinsics_source: Origem dos intrínsecos ('independent' ou 'from_stereo_pairs').
        left_intrinsics_ref: Referência (caminho ou identificador) aos intrínsecos da câmera esquerda.
        right_intrinsics_ref: Referência (caminho ou identificador) aos intrínsecos da câmera direita.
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
    median_epipolar_error: float = 0.0
    p95_epipolar_error: float = 0.0
    max_epipolar_error: float = 0.0
    epipolar_method: str = "undistorted_pinhole"
    reoptimized_intrinsics: bool = False
    initial_left_rms: Optional[float] = None
    initial_right_rms: Optional[float] = None
    calibration_date: str = field(
        default_factory=lambda: datetime.now().astimezone().isoformat()
    )
    storage_version: str = CALIBRATION_STORAGE_VERSION
    intrinsics_source: str = INTRINSICS_SOURCE_FROM_STEREO
    left_intrinsics_ref: str = ""
    right_intrinsics_ref: str = ""

    def save(self, filepath: Union[str, Path]) -> Path:
        """Serializa os parâmetros de calibração em formato .npz sem pickle.

        Garante que pair_ids seja gravado com dtype de string Unicode (<U...),
        permitindo a leitura posterior estritamente com allow_pickle=False.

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
            # Garante que pair_ids seja um array de strings Unicode nativo do numpy
            pair_ids_arr = np.array(self.pair_ids, dtype=np.str_)

            np.savez_compressed(
                str(dest),
                # Metadados
                storage_version=self.storage_version,
                calibration_date=self.calibration_date,
                num_pairs=int(self.num_pairs),
                pair_ids=pair_ids_arr,
                image_size=np.array(self.image_size, dtype=np.int32),
                chessboard_columns=int(self.chessboard_config.columns),
                chessboard_rows=int(self.chessboard_config.rows),
                square_size_x=float(self.chessboard_config.square_size_x),
                square_size_y=float(self.chessboard_config.square_size_y),
                # Parâmetros Câmera Esquerda
                K_left=self.left_camera.camera_matrix.astype(np.float64),
                D_left=self.left_camera.dist_coeffs.astype(np.float64),
                rms_left=float(self.left_camera.rms),
                mean_reproj_left=float(self.left_camera.mean_reprojection_error),
                reproj_errors_left=np.array(self.left_camera.per_view_reprojection_errors, dtype=np.float64),
                # Parâmetros Câmera Direita
                K_right=self.right_camera.camera_matrix.astype(np.float64),
                D_right=self.right_camera.dist_coeffs.astype(np.float64),
                rms_right=float(self.right_camera.rms),
                mean_reproj_right=float(self.right_camera.mean_reprojection_error),
                reproj_errors_right=np.array(self.right_camera.per_view_reprojection_errors, dtype=np.float64),
                # Geometria Estéreo
                R=self.R.astype(np.float64),
                T=self.T.astype(np.float64),
                E=self.E.astype(np.float64),
                F=self.F.astype(np.float64),
                stereo_rms=float(self.stereo_rms),
                baseline_meters=float(self.baseline_meters),
                baseline_cm=float(self.baseline_cm),
                # Métricas Epipolares Corrigidas
                epipolar_method=self.epipolar_method,
                mean_epipolar_error=float(self.mean_epipolar_error),
                median_epipolar_error=float(self.median_epipolar_error),
                p95_epipolar_error=float(self.p95_epipolar_error),
                max_epipolar_error=float(self.max_epipolar_error),
                per_view_epipolar_errors=np.array(self.per_view_epipolar_errors, dtype=np.float64),
                # Flags de reotimização
                reoptimized_intrinsics=bool(self.reoptimized_intrinsics),
                initial_left_rms=float(self.initial_left_rms) if self.initial_left_rms is not None else np.nan,
                initial_right_rms=float(self.initial_right_rms) if self.initial_right_rms is not None else np.nan,
                # Origem e rastreabilidade dos intrínsecos
                intrinsics_source=str(self.intrinsics_source),
                left_intrinsics_ref=str(self.left_intrinsics_ref),
                right_intrinsics_ref=str(self.right_intrinsics_ref),
            )
            logger.info("Calibração estéreo salva com sucesso em %s (storage_version=%s)", dest, self.storage_version)
            return dest.resolve()
        except Exception as exc:
            raise CalibrationPersistenceError(f"Falha ao salvar calibração em {dest}: {exc}") from exc

    @classmethod
    def load(
        cls,
        filepath: Union[str, Path],
        allow_legacy_pickle: bool = False,
    ) -> StereoCalibrationResult:
        """Carrega e valida rigorosamente os parâmetros de calibração salvos em arquivo .npz.

        Por padrão, opera estritamente sem pickle (allow_pickle=False). Se o arquivo for
        legado (v1.0) e contiver objetos serializados via pickle, o carregamento é bloqueado
        por segurança a menos que o chamador conceda autorização explícita com
        `allow_legacy_pickle=True`.

        Executa validações estruturais e geométricas completas:
        - Finitude de todos os coeficientes (sem NaNs ou Infs).
        - Dimensões de K, D, R, T, E e F.
        - Ortogonalidade de R (R * R^T = I) e determinante det(R) = 1.
        - Consistência da baseline com ||T||.
        - Validação física do padrão do tabuleiro e dimensões de imagem.

        Args:
            filepath: Caminho do arquivo .npz a ser carregado.
            allow_legacy_pickle: Se True, autoriza o carregamento de arquivos legados
                que contenham tipos serializados com pickle (ex: storage_version 1.0).

        Returns:
            StereoCalibrationResult: Instância restaurada e validada.

        Raises:
            CalibrationPersistenceError: Se o arquivo não existir, estiver corrompido,
                exigir pickle sem autorização prévia, ou violar restrições geométricas.
        """
        source = Path(filepath)
        if not source.exists():
            raise CalibrationPersistenceError(f"Arquivo de calibração não encontrado: {source}")

        # Tentativa de carregar sem pickle primeiro (padrão seguro)
        is_legacy = False
        try:
            raw_data = np.load(str(source), allow_pickle=False)
            data = dict(raw_data)
        except ValueError as exc:
            # Arquivo legado com arrays object (ex: storage_version 1.0)
            if not allow_legacy_pickle:
                raise CalibrationPersistenceError(
                    f"O arquivo {source.name} contém dados serializados com pickle (formato legado 1.0). "
                    "Por motivos de segurança e integridade contra código arbitrário, o carregamento de "
                    "arquivos legados exige autorização explícita via 'allow_legacy_pickle=True'."
                ) from exc

            logger.warning(
                "Carregando arquivo legado %s com allow_pickle=True sob autorização explícita.",
                source.name,
            )
            is_legacy = True
            raw_data = np.load(str(source), allow_pickle=True)
            data = dict(raw_data)
        except Exception as exc:
            raise CalibrationPersistenceError(f"Falha ao abrir arquivo {source}: {exc}") from exc

        try:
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

            # Extração de matrizes
            K_left = data["K_left"].astype(np.float64)
            D_left = data["D_left"].astype(np.float64)
            K_right = data["K_right"].astype(np.float64)
            D_right = data["D_right"].astype(np.float64)
            R = data["R"].astype(np.float64)
            T = data["T"].astype(np.float64)
            E = data["E"].astype(np.float64)
            F = data["F"].astype(np.float64)

            # 1. Validação de finitude
            for mat_name, mat in [
                ("K_left", K_left), ("D_left", D_left),
                ("K_right", K_right), ("D_right", D_right),
                ("R", R), ("T", T), ("E", E), ("F", F),
            ]:
                if not np.all(np.isfinite(mat)):
                    raise CalibrationPersistenceError(
                        f"Matriz {mat_name} contém valores inválidos (NaN ou Inf)."
                    )

            # 2. Validação de dimensões
            if K_left.shape != (3, 3) or K_right.shape != (3, 3):
                raise CalibrationPersistenceError("Matrizes intrínsecas devem possuir dimensões (3, 3).")
            if R.shape != (3, 3):
                raise CalibrationPersistenceError(f"Matriz R possui shape {R.shape}, esperado (3, 3).")
            if T.shape not in ((3, 1), (3,)):
                raise CalibrationPersistenceError(f"Vetor T possui shape {T.shape}, esperado (3, 1) ou (3,).")
            T = T.reshape(3, 1)

            if E.shape != (3, 3) or F.shape != (3, 3):
                raise CalibrationPersistenceError("Matrizes E e F devem possuir dimensões (3, 3).")

            # 3. Validação de ortogonalidade e determinante de R
            r_ortho_diff = np.linalg.norm(R @ R.T - np.eye(3))
            if r_ortho_diff > 1e-3:
                raise CalibrationPersistenceError(
                    f"Matriz R viola ortogonalidade: ||R*R^T - I|| = {r_ortho_diff:.6f} > 1e-3."
                )
            det_r = float(np.linalg.det(R))
            if abs(det_r - 1.0) > 1e-3:
                raise CalibrationPersistenceError(
                    f"Determinante de R inválido: det(R) = {det_r:.6f} (esperado 1.0 para rotação própria)."
                )

            # 4. Validação de baseline física
            baseline_stored = float(data["baseline_meters"])
            calc_baseline = float(np.linalg.norm(T))
            if abs(calc_baseline - baseline_stored) > 1e-4:
                raise CalibrationPersistenceError(
                    f"Inconsistência entre baseline armazenada ({baseline_stored:.5f} m) "
                    f"e a norma de T ({calc_baseline:.5f} m)."
                )

            # 5. Validação de configuração física do tabuleiro e imagem
            img_size_arr = data["image_size"]
            if len(img_size_arr) != 2 or img_size_arr[0] <= 0 or img_size_arr[1] <= 0:
                raise CalibrationPersistenceError(f"Resolução de imagem inválida: {img_size_arr}")
            img_size = (int(img_size_arr[0]), int(img_size_arr[1]))

            cols = int(data.get("chessboard_columns", 9))
            rows = int(data.get("chessboard_rows", 6))
            sq_x = float(data.get("square_size_x", 0.024))
            sq_y = float(data.get("square_size_y", 0.024))
            if cols < 3 or rows < 3 or sq_x <= 0 or sq_y <= 0:
                raise CalibrationPersistenceError(
                    f"Configuração do tabuleiro inválida: cols={cols}, rows={rows}, sq_x={sq_x}, sq_y={sq_y}"
                )
            cfg = ChessboardConfig(columns=cols, rows=rows, square_size_x=sq_x, square_size_y=sq_y)

            # 6. Versão e método epipolar
            version_str = str(data.get("storage_version", "1.0"))
            default_epipolar_method = "legacy_distorted" if (version_str == "1.0" or is_legacy) else "undistorted_pinhole"
            epipolar_method = str(data.get("epipolar_method", default_epipolar_method))

            # Identificação de pares
            pair_ids_raw = data.get("pair_ids", np.array([], dtype=str))
            if hasattr(pair_ids_raw, "tolist"):
                pair_ids = [str(pid) for pid in pair_ids_raw.tolist()]
            else:
                pair_ids = []

            # Resultados monoculares
            left_calib = CameraCalibrationResult(
                camera_id="left",
                rms=float(data.get("rms_left", 0.0)),
                camera_matrix=K_left,
                dist_coeffs=D_left,
                rvecs=[],
                tvecs=[],
                per_view_reprojection_errors=data.get("reproj_errors_left", np.array([])).tolist(),
                mean_reprojection_error=float(data.get("mean_reproj_left", 0.0)),
            )

            right_calib = CameraCalibrationResult(
                camera_id="right",
                rms=float(data.get("rms_right", 0.0)),
                camera_matrix=K_right,
                dist_coeffs=D_right,
                rvecs=[],
                tvecs=[],
                per_view_reprojection_errors=data.get("reproj_errors_right", np.array([])).tolist(),
                mean_reprojection_error=float(data.get("mean_reproj_right", 0.0)),
            )

            per_view_epi = data.get("per_view_epipolar_errors", np.array([])).tolist()

            # Flags de reotimização
            reopt = bool(data.get("reoptimized_intrinsics", False))
            init_l_rms = data.get("initial_left_rms", np.nan)
            init_r_rms = data.get("initial_right_rms", np.nan)
            init_l = float(init_l_rms) if np.isfinite(init_l_rms) else None
            init_r = float(init_r_rms) if np.isfinite(init_r_rms) else None

            # Origem dos intrínsecos (compatibilidade retroativa com NPZ v1.0 e v2.0)
            intrinsics_source = str(data.get("intrinsics_source", INTRINSICS_SOURCE_FROM_STEREO))
            left_intrinsics_ref = str(data.get("left_intrinsics_ref", ""))
            right_intrinsics_ref = str(data.get("right_intrinsics_ref", ""))

            result = cls(
                left_camera=left_calib,
                right_camera=right_calib,
                R=R,
                T=T,
                E=E,
                F=F,
                stereo_rms=float(data["stereo_rms"]),
                baseline_meters=calc_baseline,
                baseline_cm=calc_baseline * 100.0,
                mean_epipolar_error=float(data.get("mean_epipolar_error", 0.0)),
                median_epipolar_error=float(data.get("median_epipolar_error", 0.0)),
                p95_epipolar_error=float(data.get("p95_epipolar_error", 0.0)),
                max_epipolar_error=float(data.get("max_epipolar_error", 0.0)),
                per_view_epipolar_errors=per_view_epi,
                epipolar_method=epipolar_method,
                image_size=img_size,
                chessboard_config=cfg,
                num_pairs=int(data.get("num_pairs", len(pair_ids))),
                pair_ids=pair_ids,
                reoptimized_intrinsics=reopt,
                initial_left_rms=init_l,
                initial_right_rms=init_r,
                calibration_date=str(data.get("calibration_date", "")),
                storage_version=version_str,
                intrinsics_source=intrinsics_source,
                left_intrinsics_ref=left_intrinsics_ref,
                right_intrinsics_ref=right_intrinsics_ref,
            )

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

    Premissas do Algoritmo:
        1. Configuração estéreo frontal com pequeno ou moderado ângulo de vergência relativa.
        2. Ambas as câmeras estão montadas com orientação coplanar geral (sem inversão de 180°
           ou montagem de 90° de uma em relação à outra).
        3. O tabuleiro é planar e visível em ambas as câmeras sob orientações espaciais consistentes.

    Funcionamento:
        Calcula os vetores diretores dos cantos na primeira linha (vx) e na primeira coluna (vy).
        Se os produtos escalares dot_x e dot_y entre esquerda e direita forem ambos negativos,
        indica que o detector do OpenCV iniciou a varredura pelo canto diagonalmente oposto
        (inversão de 180°), procedendo com a inversão da ordem na imagem direita.

    Limitações Conhecidas:
        - Se uma câmera estiver montada girada em 90° em relação à outra (retrato vs paisagem),
          os vetores horizontal e vertical se permutam e a comparação direta de produto escalar
          pode ser ineficaz.
        - Em configurações com ângulos de vergência extremos (> 60°), a projeção nos eixos
          pode divergir. Nestes casos, o algoritmo sinaliza inconsistência e rejeita o par.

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


def compute_pose_distance_px(
    corners_a: np.ndarray,
    corners_b: np.ndarray,
    allow_reversed: bool = True,
) -> float:
    """Calcula a distância euclidiana média (em pixels) entre duas detecções de cantos.

    Quando `allow_reversed=True`, considera também a ordem invertida (rotação de 180°
    na varredura do detector monocular) e retorna a menor distância entre as duas.
    """
    pts_a = corners_a.reshape(-1, 2).astype(np.float64)
    pts_b = corners_b.reshape(-1, 2).astype(np.float64)
    if len(pts_a) != len(pts_b) or len(pts_a) == 0:
        return float("inf")

    dist_fwd = float(np.mean(np.linalg.norm(pts_a - pts_b, axis=1)))
    if not allow_reversed:
        return dist_fwd
    dist_rev = float(np.mean(np.linalg.norm(pts_a[::-1] - pts_b, axis=1)))
    return min(dist_fwd, dist_rev)


def check_pose_similarity(
    new_corners: np.ndarray,
    existing_corners_list: Sequence[np.ndarray],
    threshold_px: float = 20.0,
    allow_reversed: bool = True,
) -> Optional[int]:
    """Identifica se uma nova pose é excessivamente semelhante a alguma já salva.

    Calcula a distância euclidiana média entre os cantos correspondentes. Se a
    distância mínima em relação a algum par existente for inferior a threshold_px,
    retorna o índice da captura similar mais próxima.

    Args:
        new_corners: Cantos da nova captura com shape (N, 1, 2) ou (N, 2).
        existing_corners_list: Lista de cantos de capturas previamente registradas.
        threshold_px: Limiar de proximidade média em pixels (padrão 20.0 px).
        allow_reversed: Se True, também compara contra a ordem invertida (180°),
            evitando falsos negativos quando o detector monocular inicia pelo canto oposto.

    Returns:
        Optional[int]: Índice da captura similar mais próxima, ou None se diversificada.
    """
    if not existing_corners_list:
        return None

    best_idx: Optional[int] = None
    best_dist = float("inf")
    for idx, existing in enumerate(existing_corners_list):
        dist_mean = compute_pose_distance_px(
            new_corners,
            existing,
            allow_reversed=allow_reversed,
        )
        if dist_mean < threshold_px and dist_mean < best_dist:
            best_dist = dist_mean
            best_idx = idx

    return best_idx


def compute_corner_coverage(
    corners_list: Sequence[np.ndarray],
    image_size: Tuple[int, int],
    grid_cols: int = 8,
    grid_rows: int = 6,
) -> Tuple[float, np.ndarray]:
    """Calcula a cobertura espacial dos cantos detectados sobre uma grade regular da imagem.

    Divide o plano da imagem em `grid_cols x grid_rows` células e verifica o percentual
    de células visitadas por pelo menos um canto do tabuleiro.

    Args:
        corners_list: Sequência de arrays de cantos (N, 1, 2) ou (N, 2).
        image_size: Resolução da imagem (largura, altura) em pixels.
        grid_cols: Número de colunas da grade (padrão 8).
        grid_rows: Número de linhas da grade (padrão 6).

    Returns:
        Tupla (coverage_pct, cell_counts), onde `coverage_pct` varia de 0.0 a 100.0 e
        `cell_counts` possui shape (grid_rows, grid_cols) com dtype int32.
    """
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise CalibrationError(f"Resolução inválida para cálculo de cobertura: {image_size}")
    if grid_cols <= 0 or grid_rows <= 0:
        raise CalibrationError(f"Grade de cobertura inválida: ({grid_cols}, {grid_rows})")

    cell_counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    if not corners_list:
        return 0.0, cell_counts

    cell_w = width / float(grid_cols)
    cell_h = height / float(grid_rows)

    for corners in corners_list:
        pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        if pts.size == 0:
            continue
        xs = np.clip(pts[:, 0], 0.0, width - 1e-6)
        ys = np.clip(pts[:, 1], 0.0, height - 1e-6)
        col_idxs = np.clip((xs / cell_w).astype(np.int32), 0, grid_cols - 1)
        row_idxs = np.clip((ys / cell_h).astype(np.int32), 0, grid_rows - 1)
        np.add.at(cell_counts, (row_idxs, col_idxs), 1)

    covered = int(np.count_nonzero(cell_counts > 0))
    total_cells = grid_cols * grid_rows
    coverage_pct = 100.0 * covered / float(total_cells)
    return float(coverage_pct), cell_counts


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
    K_left: np.ndarray,
    D_left: np.ndarray,
    K_right: np.ndarray,
    D_right: np.ndarray,
) -> Tuple[float, List[float], Dict[str, float]]:
    """Calcula a distância média ponto-linha epipolar corrigida geometricamente.

    Metodologia e Justificativa Matemática:
        A matriz fundamental F relaciona coordenadas de imagem projetivas ideais
        (sob modelo pinhole linear sem distorção):
            x_r_ideal^T * F * x_l_ideal = 0.
        Para medir com fidelidade a congruência geométrica da geometria epipolar
        sem contaminação pela distorção radial e tangencial das lentes, os cantos
        detectados devem ser desdistorcidos para o plano linear da câmera através
        de cv2.undistortPoints com P=K. Dessa forma, as coordenadas resultantes
        permanecem na escala original de pixels (espaço no qual F foi estimada).

        Para cada par de pontos correspondentes x_l, x_r:
            - Linha epipolar na imagem direita: l_r = F * x_l = [a_r, b_r, c_r]^T
            - Linha epipolar na imagem esquerda: l_l = F^T * x_r = [a_l, b_l, c_l]^T
            - Distância de x_r a l_r: d(x_r, l_r) = |a_r*u_r + b_r*v_r + c_r| / sqrt(a_r^2 + b_r^2)
            - Distância de x_l a l_l: d(x_l, l_l) = |a_l*u_l + b_l*v_l + c_l| / sqrt(a_l^2 + b_l^2)
            - Distância simétrica de cada ponto: d_sym = (d(x_r, l_r) + d(x_l, l_l)) / 2

    Unidades: Pixels (px) no sistema de coordenadas desdistorcidas P=K.

    Args:
        image_points_left: Lista de arrays com cantos detectados na esquerda (shape (N, 1, 2)).
        image_points_right: Lista de arrays com cantos correspondentes na direita.
        F: Matriz fundamental 3x3 estimada.
        K_left: Matriz intrínseca da câmera esquerda (3x3).
        D_left: Coeficientes de distorção da câmera esquerda.
        K_right: Matriz intrínseca da câmera direita (3x3).
        D_right: Coeficientes de distorção da câmera direita.

    Returns:
        Tupla contendo:
            - float: Erro epipolar médio global em pixels.
            - List[float]: Erro epipolar médio para cada par de imagens.
            - Dict[str, float]: Dicionário estatístico com 'mean', 'median', 'p95', 'max'.

    Raises:
        CalibrationError: Se houver divergência dimensional ou valores não finitos.
    """
    if len(image_points_left) != len(image_points_right):
        raise CalibrationError(
            f"Listas de pontos possuem tamanhos distintos: {len(image_points_left)} vs {len(image_points_right)}"
        )
    if len(image_points_left) == 0:
        return 0.0, [], {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}

    # Validação de finitude das matrizes de projeção
    for name, mat in [("F", F), ("K_left", K_left), ("D_left", D_left), ("K_right", K_right), ("D_right", D_right)]:
        if not np.all(np.isfinite(mat)):
            raise CalibrationError(f"Matriz {name} contém valores não finitos em compute_epipolar_errors.")

    per_view_errors: List[float] = []
    all_point_distances: List[float] = []

    for idx, (pts_l, pts_r) in enumerate(zip(image_points_left, image_points_right)):
        p_l = pts_l.reshape(-1, 1, 2).astype(np.float32)
        p_r = pts_r.reshape(-1, 1, 2).astype(np.float32)

        if len(p_l) != len(p_r):
            raise CalibrationError(f"Par {idx}: número de pontos diverge ({len(p_l)} vs {len(p_r)}).")

        if not np.all(np.isfinite(p_l)) or not np.all(np.isfinite(p_r)):
            raise CalibrationError(f"Par {idx}: coordenadas contêm valores não finitos.")

        # Desdistorção de coordenadas para espaço de pixel linear (P=K)
        u_left = cv2.undistortPoints(p_l, K_left, D_left, P=K_left)
        u_right = cv2.undistortPoints(p_r, K_right, D_right, P=K_right)

        u_l_2d = u_left.reshape(-1, 2)
        u_r_2d = u_right.reshape(-1, 2)

        # Linhas epipolares na imagem direita: l_r = F * x_l
        lines_r = cv2.computeCorrespondEpilines(u_left, 1, F).reshape(-1, 3)
        # Linhas epipolares na imagem esquerda: l_l = F^T * x_r
        lines_l = cv2.computeCorrespondEpilines(u_right, 2, F).reshape(-1, 3)

        # Distância ponto-linha: |a*x + b*y + c| / sqrt(a^2 + b^2)
        denom_r = np.sqrt(lines_r[:, 0] ** 2 + lines_r[:, 1] ** 2)
        denom_r = np.where(denom_r == 0, 1e-8, denom_r)
        dist_r = np.abs(lines_r[:, 0] * u_r_2d[:, 0] + lines_r[:, 1] * u_r_2d[:, 1] + lines_r[:, 2]) / denom_r

        denom_l = np.sqrt(lines_l[:, 0] ** 2 + lines_l[:, 1] ** 2)
        denom_l = np.where(denom_l == 0, 1e-8, denom_l)
        dist_l = np.abs(lines_l[:, 0] * u_l_2d[:, 0] + lines_l[:, 1] * u_l_2d[:, 1] + lines_l[:, 2]) / denom_l

        dist_sym = (dist_r + dist_l) / 2.0
        view_mean = float(np.mean(dist_sym))
        per_view_errors.append(view_mean)
        all_point_distances.extend(dist_sym.tolist())

    if all_point_distances:
        arr_dist = np.array(all_point_distances, dtype=np.float64)
        mean_val = float(np.mean(arr_dist))
        median_val = float(np.median(arr_dist))
        p95_val = float(np.percentile(arr_dist, 95))
        max_val = float(np.max(arr_dist))
    else:
        mean_val = median_val = p95_val = max_val = 0.0

    stats = {
        "mean": mean_val,
        "median": median_val,
        "p95": p95_val,
        "max": max_val,
    }

    return mean_val, per_view_errors, stats


def compute_monocular_residuals_with_pnp(
    object_points: List[np.ndarray],
    image_points: List[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[float, List[float]]:
    """Calcula o RMS de reprojeção monocular ajustando a pose via solvePnP.

    Utilizado principalmente para recalcular métricas monoculares consistentes
    quando os parâmetros intrínsecos são reotimizados na calibração estéreo.

    Args:
        object_points: Lista de malhas 3D do tabuleiro.
        image_points: Lista de cantos 2D observados na imagem.
        camera_matrix: Matriz intrínseca K.
        dist_coeffs: Coeficientes de distorção D.

    Returns:
        Tupla (rms_global, lista_de_rms_por_imagem).
    """
    per_view: List[float] = []
    total_sq_err = 0.0
    total_points = 0

    for objp, imgp in zip(object_points, image_points):
        pts_2d = imgp.reshape(-1, 2)
        success, rvec, tvec = cv2.solvePnP(
            objp,
            pts_2d,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if success:
            proj_pts, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
            proj_2d = proj_pts.reshape(-1, 2)
            sq_err = np.sum((pts_2d - proj_2d) ** 2)
            rms_i = float(np.sqrt(sq_err / len(pts_2d)))
            per_view.append(rms_i)
            total_sq_err += sq_err
            total_points += len(pts_2d)
        else:
            per_view.append(float("nan"))

    global_rms = float(np.sqrt(total_sq_err / total_points)) if total_points > 0 else 0.0
    return global_rms, per_view


def calibrate_intrinsics_from_corners(
    image_ids: Sequence[str],
    corners_list: Sequence[np.ndarray],
    image_size: Tuple[int, int],
    config: Optional[ChessboardConfig] = None,
    camera_id: str = "left",
    holdout_fraction: float = 0.2,
    seed: int = 42,
    focus_note: str = "",
    device_description: str = "",
    similarity_threshold_px: float = 20.0,
    coverage_grid: Tuple[int, int] = (8, 6),
    discarded_no_detection: Optional[Sequence[str]] = None,
) -> IntrinsicsCalibration:
    """Executa calibração intrínseca independente a partir de cantos já detectados.

    Fluxo:
    1. Filtra poses quase duplicadas via `check_pose_similarity` e registra descartes.
    2. Separa conjunto holdout ANTES do ajuste usando semente aleatória fixa (`seed`).
    3. Ajusta K e D exclusivamente no conjunto de treino via `cv2.calibrateCameraExtended`
       (com fallback para `cv2.calibrateCamera` caso indisponível).
    4. Avalia o conjunto holdout com `cv2.solvePnP` mantendo K e D fixos (sem reotimização).
    5. Calcula cobertura espacial em grade (`coverage_grid`) sobre o conjunto de treino
       e diagnósticos geométricos (deslocamento do ponto principal, razão fx/fy, incertezas).

    Args:
        image_ids: Identificadores das imagens válidas com cantos detectados.
        corners_list: Lista de cantos 2D correspondentes (shape (N, 1, 2) ou (N, 2)).
        image_size: Resolução das imagens (largura, altura) em pixels.
        config: Configuração do tabuleiro de xadrez. Se None, usa padrão (9x6, 24 mm).
        camera_id: Identificador da câmera ('left' ou 'right').
        holdout_fraction: Fração de poses válidas reservadas para holdout (0.0 a < 1.0).
        seed: Semente fixa para separação reprodutível de holdout.
        focus_note: Nota livre sobre a configuração de foco durante a captura.
        device_description: Descrição livre do dispositivo de captura.
        similarity_threshold_px: Limiar em pixels para descartar poses quase duplicadas.
        coverage_grid: Dimensões (colunas, linhas) da grade de cobertura espacial.
        discarded_no_detection: Lista opcional de IDs descartados na etapa de detecção.

    Returns:
        IntrinsicsCalibration: Estrutura completa persistível em .npz sem pickle.

    Raises:
        CalibrationError: Se parâmetros forem inválidos ou o OpenCV falhar.
        InsufficientPairsError: Se restarem menos de 3 poses para o conjunto de ajuste.
    """
    if camera_id not in VALID_CAMERA_IDS:
        raise CalibrationError(
            f"camera_id inválido: {camera_id!r}. Utilize 'left' ou 'right'."
        )
    if not (0.0 <= holdout_fraction < 1.0):
        raise CalibrationError(
            f"holdout_fraction deve estar no intervalo [0.0, 1.0), recebido: {holdout_fraction}"
        )
    if len(image_ids) != len(corners_list):
        raise CalibrationError(
            f"image_ids ({len(image_ids)}) e corners_list ({len(corners_list)}) têm tamanhos distintos."
        )

    if config is None:
        config = ChessboardConfig()

    no_det_list = [str(x) for x in (discarded_no_detection or [])]

    # 1. Filtro de poses quase duplicadas (reutilizando check_pose_similarity)
    kept_ids: List[str] = []
    kept_corners: List[np.ndarray] = []
    discarded_duplicates: List[Dict[str, Any]] = []

    for img_id, raw_corners in zip(image_ids, corners_list):
        corners_arr = np.asarray(raw_corners, dtype=np.float32).reshape(-1, 1, 2)
        if len(corners_arr) != config.total_corners:
            no_det_list.append(str(img_id))
            continue

        sim_idx: Optional[int] = None
        if similarity_threshold_px > 0.0 and kept_corners:
            sim_idx = check_pose_similarity(
                corners_arr,
                kept_corners,
                threshold_px=similarity_threshold_px,
                allow_reversed=True,
            )

        if sim_idx is not None:
            dist_px = compute_pose_distance_px(
                corners_arr, kept_corners[sim_idx], allow_reversed=True
            )
            discarded_duplicates.append(
                {
                    "image_id": str(img_id),
                    "similar_to": kept_ids[sim_idx],
                    "mean_dist_px": float(dist_px),
                }
            )
            logger.info(
                "[%s] Pose quase duplicada descartada: %s (semelhante a %s, dist=%.2f px < %.1f px)",
                camera_id,
                img_id,
                kept_ids[sim_idx],
                dist_px,
                similarity_threshold_px,
            )
            continue

        kept_ids.append(str(img_id))
        kept_corners.append(corners_arr)

    total_kept = len(kept_ids)
    if total_kept < 3:
        raise InsufficientPairsError(
            f"Poses insuficientes para calibrar câmera {camera_id} após filtragem: "
            f"{total_kept} válidas (mínimo 3; sem detecção={len(no_det_list)}, "
            f"duplicadas={len(discarded_duplicates)})."
        )

    # 2. Separação aleatória do holdout ANTES do ajuste (seed fixa)
    holdout_indices: List[int] = []
    if holdout_fraction > 0.0 and total_kept >= 4:
        n_holdout = int(round(total_kept * holdout_fraction))
        n_holdout = max(1, min(n_holdout, total_kept - 3))
        rng = np.random.default_rng(int(seed))
        chosen = sorted(rng.choice(total_kept, size=n_holdout, replace=False).tolist())
        holdout_indices = chosen

    holdout_set = set(holdout_indices)
    train_indices = [i for i in range(total_kept) if i not in holdout_set]

    if len(train_indices) < 3:
        raise InsufficientPairsError(
            f"Conjunto de ajuste da câmera {camera_id} ficou com apenas {len(train_indices)} poses "
            "(mínimo 3)."
        )

    objp = config.generate_object_points()
    train_ids = [kept_ids[i] for i in train_indices]
    train_corners = [kept_corners[i] for i in train_indices]
    train_obj = [objp.copy() for _ in train_indices]

    holdout_ids = [kept_ids[i] for i in holdout_indices]
    holdout_corners = [kept_corners[i] for i in holdout_indices]
    holdout_obj = [objp.copy() for _ in holdout_indices]

    # 3. Ajuste monocular exclusivo no conjunto de treino
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    std_dev_intrinsics: Optional[np.ndarray] = None

    try:
        if hasattr(cv2, "calibrateCameraExtended"):
            (
                ret_rms,
                K,
                D,
                rvecs,
                tvecs,
                std_int,
                _std_ext,
                _per_view_ext,
            ) = cv2.calibrateCameraExtended(
                objectPoints=train_obj,
                imagePoints=train_corners,
                imageSize=image_size,
                cameraMatrix=None,
                distCoeffs=None,
                criteria=criteria,
            )
            std_dev_intrinsics = np.asarray(std_int, dtype=np.float64).ravel()
        else:
            ret_rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
                objectPoints=train_obj,
                imagePoints=train_corners,
                imageSize=image_size,
                cameraMatrix=None,
                distCoeffs=None,
                criteria=criteria,
            )
    except Exception as exc:
        raise CalibrationError(
            f"Falha na calibração intrínseca independente da câmera {camera_id}: {exc}"
        ) from exc

    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)

    # Erro RMS individual por imagem no treino
    per_view_errors: List[float] = []
    for i in range(len(train_obj)):
        proj_pts, _ = cv2.projectPoints(train_obj[i], rvecs[i], tvecs[i], K, D)
        pts_actual = train_corners[i].reshape(-1, 2)
        pts_proj = proj_pts.reshape(-1, 2)
        err_sq = float(np.sum((pts_actual - pts_proj) ** 2))
        per_view_errors.append(float(np.sqrt(err_sq / len(pts_actual))))

    # 4. Avaliação no holdout via solvePnP com K e D estritamente fixos
    holdout_rms: Optional[float] = None
    holdout_per_view_errors: List[float] = []
    if holdout_ids:
        holdout_rms, holdout_per_view_errors = compute_monocular_residuals_with_pnp(
            holdout_obj, holdout_corners, K, D
        )

    # 5. Cobertura espacial na grade (somente conjunto de ajuste)
    coverage_pct, cell_counts = compute_corner_coverage(
        train_corners,
        image_size=image_size,
        grid_cols=int(coverage_grid[0]),
        grid_rows=int(coverage_grid[1]),
    )

    # 6. Diagnósticos de condicionamento
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    dx = cx - (image_size[0] / 2.0)
    dy = cy - (image_size[1] / 2.0)
    offset_norm = float(np.hypot(dx, dy))
    fx_fy_ratio = float(fx / fy) if fy != 0.0 else float("nan")

    logger.info(
        "Intrínsecos independentes [%s]: treino=%d, holdout=%d, descartes=(sem_det=%d, dup=%d), "
        "RMS treino=%.4f px, RMS holdout=%s, cobertura=%.1f%%, fx=%.1f, fy=%.1f, cx=%.1f, cy=%.1f",
        camera_id,
        len(train_ids),
        len(holdout_ids),
        len(no_det_list),
        len(discarded_duplicates),
        float(ret_rms),
        f"{holdout_rms:.4f} px" if holdout_rms is not None else "N/A",
        coverage_pct,
        fx,
        fy,
        cx,
        cy,
    )

    return IntrinsicsCalibration(
        camera_id=camera_id,
        device_description=device_description,
        image_size=(int(image_size[0]), int(image_size[1])),
        K=K,
        D=D,
        rms=float(ret_rms),
        per_view_errors=per_view_errors,
        image_ids=train_ids,
        holdout_image_ids=holdout_ids,
        holdout_rms=holdout_rms,
        holdout_per_view_errors=holdout_per_view_errors,
        chessboard_config=config,
        focus_note=focus_note,
        coverage_pct=coverage_pct,
        storage_version=INTRINSICS_STORAGE_VERSION,
        coverage_grid=(int(coverage_grid[0]), int(coverage_grid[1])),
        coverage_cell_counts=cell_counts,
        principal_point_offset_px=(float(dx), float(dy)),
        principal_point_offset_norm_px=offset_norm,
        fx_fy_ratio=fx_fy_ratio,
        std_deviations_intrinsics=std_dev_intrinsics,
        discarded_no_detection=no_det_list,
        discarded_duplicates=discarded_duplicates,
        seed=int(seed),
        holdout_fraction=float(holdout_fraction),
        similarity_threshold_px=float(similarity_threshold_px),
    )


def calibrate_intrinsics(
    image_paths: Sequence[Union[str, Path]],
    config: Optional[ChessboardConfig] = None,
    camera_id: str = "left",
    holdout_fraction: float = 0.2,
    seed: int = 42,
    focus_note: str = "",
    device_description: str = "",
    similarity_threshold_px: float = 20.0,
    coverage_grid: Tuple[int, int] = (8, 6),
    prefer_sb: bool = True,
) -> IntrinsicsCalibration:
    """Executa calibração intrínseca independente a partir de arquivos de imagem em disco.

    Detecta os cantos do tabuleiro com `detect_corners`, descarta imagens sem detecção
    ou poses quase duplicadas, separa um conjunto holdout aleatório (com seed fixa)
    antes do ajuste, estima K e D no conjunto de ajuste, avalia o holdout com solvePnP
    mantendo K e D fixos e calcula cobertura espacial e diagnósticos.

    Args:
        image_paths: Sequência de caminhos de imagens da câmera individual.
        config: Configuração do tabuleiro (padrão 9x6, 24 mm).
        camera_id: Identificador da câmera ('left' ou 'right').
        holdout_fraction: Fração de imagens válidas reservada para holdout (padrão 0.2).
        seed: Semente fixa para separação reprodutível de holdout.
        focus_note: Nota livre informada pelo usuário sobre o estado do foco.
        device_description: Descrição livre do dispositivo de captura.
        similarity_threshold_px: Limiar em pixels para descarte de poses quase duplicadas.
        coverage_grid: Dimensões (colunas, linhas) da grade de cobertura espacial (padrão 8x6).
        prefer_sb: Se True, prioriza findChessboardCornersSB na detecção de cantos.

    Returns:
        IntrinsicsCalibration: Parâmetros intrínsecos, métricas de holdout e diagnósticos.

    Raises:
        CalibrationError: Se houver incompatibilidade de resolução ou erro de calibração.
        InsufficientPairsError: Se não houver imagens válidas suficientes (>= 3 no treino).
    """
    if config is None:
        config = ChessboardConfig()

    if not image_paths:
        raise InsufficientPairsError(
            f"Nenhuma imagem fornecida para calibração intrínseca da câmera {camera_id}."
        )

    detected_ids: List[str] = []
    detected_corners: List[np.ndarray] = []
    discarded_no_detection: List[str] = []
    image_size: Optional[Tuple[int, int]] = None

    for raw_path in image_paths:
        path = Path(raw_path)
        img_id = path.stem
        img = cv2.imread(str(path))
        if img is None:
            logger.warning("[%s] Falha ao ler imagem %s; descartando.", camera_id, path)
            discarded_no_detection.append(img_id)
            continue

        cur_size = (int(img.shape[1]), int(img.shape[0]))
        if image_size is None:
            image_size = cur_size
        elif cur_size != image_size:
            raise CalibrationError(
                f"Resolução incompatível na imagem {path.name}: {cur_size} vs esperado {image_size}."
            )

        det = detect_corners(img, config=config, prefer_sb=prefer_sb, annotate=False)
        if not det.found or det.corners is None:
            logger.info("[%s] Tabuleiro não detectado em %s; descartando.", camera_id, path.name)
            discarded_no_detection.append(img_id)
            continue

        detected_ids.append(img_id)
        detected_corners.append(det.corners)

    if image_size is None or len(detected_ids) < 3:
        raise InsufficientPairsError(
            f"Detecções válidas insuficientes para câmera {camera_id}: "
            f"{len(detected_ids)} detectadas de {len(image_paths)} imagens "
            f"(sem detecção: {len(discarded_no_detection)})."
        )

    return calibrate_intrinsics_from_corners(
        image_ids=detected_ids,
        corners_list=detected_corners,
        image_size=image_size,
        config=config,
        camera_id=camera_id,
        holdout_fraction=holdout_fraction,
        seed=seed,
        focus_note=focus_note,
        device_description=device_description,
        similarity_threshold_px=similarity_threshold_px,
        coverage_grid=coverage_grid,
        discarded_no_detection=discarded_no_detection,
    )


def _solve_pnp_poses(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Estima rvecs e tvecs por vista via solvePnP mantendo K e D fixos."""
    rvecs: List[np.ndarray] = []
    tvecs: List[np.ndarray] = []
    for objp, imgp in zip(object_points, image_points):
        pts_2d = imgp.reshape(-1, 2)
        success, rvec, tvec = cv2.solvePnP(
            objp,
            pts_2d,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if success:
            rvecs.append(rvec)
            tvecs.append(tvec)
    return rvecs, tvecs


def _validate_external_intrinsics(
    intrinsics: IntrinsicsCalibration,
    expected_camera_id: str,
    image_size: Tuple[int, int],
    chessboard_config: ChessboardConfig,
) -> None:
    """Valida compatibilidade de câmera, resolução e tabuleiro de intrínsecos externos."""
    if intrinsics.camera_id != expected_camera_id:
        raise CalibrationError(
            f"Intrínsecos fornecidos para câmera '{expected_camera_id}' pertencem à câmera "
            f"'{intrinsics.camera_id}' (arquivo: {intrinsics.source_path or 'em memória'})."
        )

    if tuple(intrinsics.image_size) != (int(image_size[0]), int(image_size[1])):
        raise CalibrationError(
            f"Resolução incompatível nos intrínsecos da câmera '{expected_camera_id}': "
            f"intrínsecos={intrinsics.image_size} vs pares estéreo={image_size}."
        )

    ext_cfg = intrinsics.chessboard_config
    if (
        ext_cfg.columns != chessboard_config.columns
        or ext_cfg.rows != chessboard_config.rows
        or abs(ext_cfg.square_size_x - chessboard_config.square_size_x) > 1e-6
        or abs(ext_cfg.square_size_y - chessboard_config.square_size_y) > 1e-6
    ):
        raise CalibrationError(
            f"Configuração do tabuleiro incompatível nos intrínsecos da câmera '{expected_camera_id}': "
            f"intrínsecos=({ext_cfg.columns}x{ext_cfg.rows}, "
            f"{ext_cfg.square_size_x * 1000:.2f}x{ext_cfg.square_size_y * 1000:.2f} mm) vs "
            f"pares estéreo=({chessboard_config.columns}x{chessboard_config.rows}, "
            f"{chessboard_config.square_size_x * 1000:.2f}x{chessboard_config.square_size_y * 1000:.2f} mm)."
        )


def _format_intrinsics_ref(intrinsics: IntrinsicsCalibration) -> str:
    """Gera referência textual rastreável para um IntrinsicsCalibration."""
    if intrinsics.source_path:
        return str(intrinsics.source_path)
    return f"in_memory:{intrinsics.camera_id}:{intrinsics.created_at}"


def calibrate_stereo_system(
    object_points: List[np.ndarray],
    image_points_left: List[np.ndarray],
    image_points_right: List[np.ndarray],
    image_size: Tuple[int, int],
    chessboard_config: Optional[ChessboardConfig] = None,
    pair_ids: Optional[List[str]] = None,
    fix_intrinsic: bool = True,
    left_intrinsics: Optional[IntrinsicsCalibration] = None,
    right_intrinsics: Optional[IntrinsicsCalibration] = None,
) -> StereoCalibrationResult:
    """Executa a calibração estéreo (com intrínsecos independentes ou modo legado).

    Fluxo:
    - Modo independente (`left_intrinsics` e `right_intrinsics` fornecidos):
      1. Valida compatibilidade de `camera_id`, `image_size` e `chessboard_config`.
      2. Mantém K e D estritamente fixos (`CALIB_FIX_INTRINSIC`) em `cv2.stereoCalibrate`.
      3. Calcula métricas monoculares nos pares estéreo via `compute_monocular_residuals_with_pnp`.
      4. Registra `intrinsics_source="independent"` e referências aos intrínsecos usados.
    - Modo legado (`left_intrinsics=None` e `right_intrinsics=None`):
      1. Calibra cada câmera individualmente sobre os próprios pares estéreo com `calibrate_single_camera`.
      2. Executa `cv2.stereoCalibrate` (`CALIB_FIX_INTRINSIC` se `fix_intrinsic=True`, ou conjunta).
      3. Registra `intrinsics_source="from_stereo_pairs"`, preservando exatamente os resultados legados.

    Args:
        object_points: Lista de coordenadas físicas 3D (shape (N, 3), metros).
        image_points_left: Lista de cantos 2D na câmera esquerda.
        image_points_right: Lista de cantos 2D na câmera direita.
        image_size: Resolução original (largura, altura) em pixels.
        chessboard_config: Configuração física do tabuleiro de xadrez.
        pair_ids: Identificadores correspondentes dos pares de imagens.
        fix_intrinsic: Se True, fixa os intrínsecos durante a calibração estéreo.
            Com intrínsecos externos fornecidos, deve ser True.
        left_intrinsics: Calibração intrínseca independente opcional da câmera esquerda.
        right_intrinsics: Calibração intrínseca independente opcional da câmera direita.

    Returns:
        StereoCalibrationResult: Resultado completo consolidado.

    Raises:
        InsufficientPairsError: Se houver menos de 3 pares.
        CalibrationError: Se houver incompatibilidade nos intrínsecos ou falha do OpenCV.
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

    has_left_ext = left_intrinsics is not None
    has_right_ext = right_intrinsics is not None
    if has_left_ext != has_right_ext:
        raise CalibrationError(
            "Forneça ambos 'left_intrinsics' e 'right_intrinsics' para calibração com intrínsecos "
            "independentes, ou omita ambos para o modo legado."
        )

    use_independent = has_left_ext and has_right_ext

    if use_independent:
        assert left_intrinsics is not None and right_intrinsics is not None
        if not fix_intrinsic:
            raise CalibrationError(
                "Quando 'left_intrinsics' e 'right_intrinsics' são fornecidos, os intrínsecos "
                "devem permanecer fixos (fix_intrinsic=True / CALIB_FIX_INTRINSIC)."
            )

        _validate_external_intrinsics(left_intrinsics, "left", image_size, chessboard_config)
        _validate_external_intrinsics(right_intrinsics, "right", image_size, chessboard_config)

        K_left_in = left_intrinsics.K.astype(np.float64).copy()
        D_left_in = left_intrinsics.D.astype(np.float64).copy()
        K_right_in = right_intrinsics.K.astype(np.float64).copy()
        D_right_in = right_intrinsics.D.astype(np.float64).copy()

        logger.info(
            "Usando intrínsecos independentes externos (CALIB_FIX_INTRINSIC): left=%s, right=%s",
            _format_intrinsics_ref(left_intrinsics),
            _format_intrinsics_ref(right_intrinsics),
        )

        # Métricas monoculares nos pares estéreo via solvePnP (K/D estritamente fixos)
        rms_l_pnp, per_view_l_pnp = compute_monocular_residuals_with_pnp(
            object_points, image_points_left, K_left_in, D_left_in
        )
        rms_r_pnp, per_view_r_pnp = compute_monocular_residuals_with_pnp(
            object_points, image_points_right, K_right_in, D_right_in
        )
        rvecs_l, tvecs_l = _solve_pnp_poses(object_points, image_points_left, K_left_in, D_left_in)
        rvecs_r, tvecs_r = _solve_pnp_poses(object_points, image_points_right, K_right_in, D_right_in)

        mean_l_pnp = float(np.nanmean(per_view_l_pnp)) if per_view_l_pnp else 0.0
        mean_r_pnp = float(np.nanmean(per_view_r_pnp)) if per_view_r_pnp else 0.0

        left_calib = CameraCalibrationResult(
            camera_id="left",
            rms=rms_l_pnp,
            camera_matrix=K_left_in,
            dist_coeffs=D_left_in,
            rvecs=rvecs_l,
            tvecs=tvecs_l,
            per_view_reprojection_errors=per_view_l_pnp,
            mean_reprojection_error=mean_l_pnp,
        )
        right_calib = CameraCalibrationResult(
            camera_id="right",
            rms=rms_r_pnp,
            camera_matrix=K_right_in,
            dist_coeffs=D_right_in,
            rvecs=rvecs_r,
            tvecs=tvecs_r,
            per_view_reprojection_errors=per_view_r_pnp,
            mean_reprojection_error=mean_r_pnp,
        )
        initial_left_rms = left_intrinsics.rms
        initial_right_rms = right_intrinsics.rms
        intrinsics_source = INTRINSICS_SOURCE_INDEPENDENT
        left_intrinsics_ref = _format_intrinsics_ref(left_intrinsics)
        right_intrinsics_ref = _format_intrinsics_ref(right_intrinsics)
    else:
        # 1. Calibração individual esquerda (Zhang — modo legado sobre pares estéreo)
        logger.info("Executando calibração individual da Câmera Esquerda...")
        left_calib = calibrate_single_camera(
            object_points, image_points_left, image_size, camera_id="left"
        )

        # 2. Calibração individual direita (Zhang — modo legado sobre pares estéreo)
        logger.info("Executando calibração individual da Câmera Direita...")
        right_calib = calibrate_single_camera(
            object_points, image_points_right, image_size, camera_id="right"
        )

        initial_left_rms = left_calib.rms
        initial_right_rms = right_calib.rms
        intrinsics_source = INTRINSICS_SOURCE_FROM_STEREO
        left_intrinsics_ref = ""
        right_intrinsics_ref = ""

    # 3. Calibração estéreo
    effective_fix_intrinsic = True if use_independent else fix_intrinsic
    logger.info(
        "Executando cv2.stereoCalibrate (fix_intrinsic=%s, intrinsics_source=%s)...",
        effective_fix_intrinsic,
        intrinsics_source,
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    flags = 0
    if effective_fix_intrinsic:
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

    # Atualiza matrizes caso não tenham sido fixadas e recalcula métricas monoculares coerentes
    reopt = not effective_fix_intrinsic
    if reopt:
        logger.info("Intrínsecos reotimizados conjuntamente. Recalculando resíduos monoculares coerentes...")
        left_calib.camera_matrix = K_left_opt
        left_calib.dist_coeffs = D_left_opt
        reopt_rms_l, per_view_reproj_l = compute_monocular_residuals_with_pnp(
            object_points, image_points_left, K_left_opt, D_left_opt
        )
        left_calib.rms = reopt_rms_l
        left_calib.per_view_reprojection_errors = per_view_reproj_l
        left_calib.mean_reprojection_error = float(np.mean(per_view_reproj_l))

        right_calib.camera_matrix = K_right_opt
        right_calib.dist_coeffs = D_right_opt
        reopt_rms_r, per_view_reproj_r = compute_monocular_residuals_with_pnp(
            object_points, image_points_right, K_right_opt, D_right_opt
        )
        right_calib.rms = reopt_rms_r
        right_calib.per_view_reprojection_errors = per_view_reproj_r
        right_calib.mean_reprojection_error = float(np.mean(per_view_reproj_r))

    # 4. Cálculo da Baseline física
    baseline_meters = float(np.linalg.norm(T))
    baseline_cm = baseline_meters * 100.0

    # 5. Cálculo dos erros epipolares corrigidos (com desdistorção P=K)
    mean_epi, per_view_epi, stats_epi = compute_epipolar_errors(
        image_points_left=image_points_left,
        image_points_right=image_points_right,
        F=F,
        K_left=left_calib.camera_matrix,
        D_left=left_calib.dist_coeffs,
        K_right=right_calib.camera_matrix,
        D_right=right_calib.dist_coeffs,
    )

    logger.info(
        "Calibração estéreo concluída: RMS=%.4f px, Baseline=%.2f cm, "
        "Erro Epipolar Médio=%.4f px (Mediana=%.4f px, Max=%.4f px, origem=%s)",
        ret_stereo_rms,
        baseline_cm,
        mean_epi,
        stats_epi["median"],
        stats_epi["max"],
        intrinsics_source,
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
        median_epipolar_error=stats_epi["median"],
        p95_epipolar_error=stats_epi["p95"],
        max_epipolar_error=stats_epi["max"],
        per_view_epipolar_errors=per_view_epi,
        epipolar_method="undistorted_pinhole",
        image_size=image_size,
        chessboard_config=chessboard_config,
        num_pairs=len(object_points),
        pair_ids=pair_ids,
        reoptimized_intrinsics=reopt,
        initial_left_rms=initial_left_rms if (reopt or use_independent) else None,
        initial_right_rms=initial_right_rms if (reopt or use_independent) else None,
        storage_version=CALIBRATION_STORAGE_VERSION,
        intrinsics_source=intrinsics_source,
        left_intrinsics_ref=left_intrinsics_ref,
        right_intrinsics_ref=right_intrinsics_ref,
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
    - modified_time: data/hora da modificação do arquivo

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
