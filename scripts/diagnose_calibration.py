#!/usr/bin/env python3
"""Script de diagnóstico, experimentação e validação offline da calibração estéreo (PackMeasure).

Permite:
1. Validar a detecção de cantos do padrão de xadrez em pares salvos em disco.
2. Executar calibrações independentes sobre subconjuntos selecionados (--exclude, --select).
3. Avaliar a generalização em conjunto holdout de poses reservadas não utilizadas no ajuste.
4. Executar calibração individual (Zhang) e estéreo (fixando intrínsecos ou reotimizando).
5. Calcular métricas epipolares corrigidas via desdistorção (P=K): média, mediana, p95 e máx.
6. Avaliar a diversidade angular do tabuleiro a partir dos vetores de rotação (pitch, yaw, roll).
7. Comparar parâmetros intrínsecos, extrínsecos e métricas entre múltiplos experimentos.
8. Executar automaticamente a bateria de Experimentos A, B, C e D (--run-experiments).
9. Inspecionar e validar arquivos .npz (versão 2.0 ou legados 1.0).

Uso:
    python scripts/diagnose_calibration.py --dataset data/calibration/pairs/
    python scripts/diagnose_calibration.py --dataset data/calibration/pairs/ \\
        --left-intrinsics data/calibration/intrinsics/left/intrinsics_left.npz \\
        --right-intrinsics data/calibration/intrinsics/right/intrinsics_right.npz \\
        --output data/calibration/stereo_calibration_independent.npz
    python scripts/diagnose_calibration.py --exclude calib_20261128_203439_790 calib_20261128_203445_306
    python scripts/diagnose_calibration.py --run-experiments
    python scripts/diagnose_calibration.py --compare data/calibration/experiment_*.npz
    python scripts/diagnose_calibration.py --inspect data/calibration/stereo_calibration.npz
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Adiciona o diretório raiz ao path para importar src
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import (
    CALIBRATION_STORAGE_VERSION,
    CalibrationError,
    CameraCalibrationResult,
    ChessboardConfig,
    CornerDetectionResult,
    IntrinsicsCalibration,
    StereoCalibrationResult,
    StereoCornerResult,
    calibrate_stereo_system,
    check_pose_similarity,
    compute_epipolar_errors,
    compute_monocular_residuals_with_pnp,
    detect_stereo_corners,
    list_saved_calibration_pairs,
)

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("diagnose_calibration")


def parse_arguments() -> argparse.Namespace:
    """Configura e analisa os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Diagnóstico e experimentação de calibração estéreo offline do PackMeasure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    group_data = parser.add_argument_group("Dataset e Arquivos")
    group_data.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="data/calibration/pairs",
        help="Diretório contendo os pares de imagens salvos (*_left.png e *_right.png).",
    )
    group_data.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/calibration/stereo_calibration.npz",
        help="Caminho do arquivo .npz para gravação dos parâmetros de calibração.",
    )
    group_data.add_argument(
        "--inspect",
        "-i",
        type=str,
        default=None,
        help="Inspeciona e exibe parâmetros e métricas de um arquivo .npz de calibração salvo.",
    )
    group_data.add_argument(
        "--allow-legacy-pickle",
        action="store_true",
        help="Autoriza explicitamente o carregamento com pickle de arquivos legados (v1.0).",
    )
    group_data.add_argument(
        "--compare",
        type=str,
        nargs="+",
        default=None,
        help="Compara dois ou mais arquivos .npz de calibração lado a lado.",
    )
    group_data.add_argument(
        "--run-experiments",
        action="store_true",
        help="Executa a bateria completa de Experimentos A, B, C e D e gera relatório comparativo.",
    )
    group_data.add_argument(
        "--export-annotated",
        action="store_true",
        help="Salva as imagens com os cantos detectados desenhados em <dataset>/annotated/.",
    )

    group_subsets = parser.add_argument_group("Subconjuntos e Holdout")
    group_subsets.add_argument(
        "--exclude",
        type=str,
        nargs="+",
        default=None,
        help="Identificadores de pares a serem excluídos do treinamento (sem apagar arquivos).",
    )
    group_subsets.add_argument(
        "--select",
        type=str,
        nargs="+",
        default=None,
        help="Identificadores de pares específicos a serem selecionados para o treinamento.",
    )
    group_subsets.add_argument(
        "--holdout",
        type=str,
        nargs="+",
        default=None,
        help="Identificadores de pares reservados exclusivamente para teste cego de generalização.",
    )

    group_pattern = parser.add_argument_group("Padrão do Tabuleiro")
    group_pattern.add_argument(
        "--cols",
        type=int,
        default=9,
        help="Quantidade de cantos internos horizontais (largura).",
    )
    group_pattern.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Quantidade de cantos internos verticais (altura).",
    )
    group_pattern.add_argument(
        "--square-size",
        "-s",
        type=float,
        default=24.0,
        help="Tamanho do lado do quadrado do tabuleiro impresso em milímetros.",
    )
    group_pattern.add_argument(
        "--square-size-x",
        type=float,
        default=None,
        help="Tamanho do lado em X (mm) caso diferente de Y. Sobrescreve --square-size.",
    )
    group_pattern.add_argument(
        "--square-size-y",
        type=float,
        default=None,
        help="Tamanho do lado em Y (mm) caso diferente de X. Sobrescreve --square-size.",
    )

    group_mode = parser.add_argument_group("Modo de Execução e Otimização")
    group_mode.add_argument(
        "--detect-only",
        action="store_true",
        help="Executa apenas a detecção e correspondência de cantos, sem rodar a otimização.",
    )
    group_mode.add_argument(
        "--reoptimize-intrinsics",
        action="store_true",
        help="Permite reotimizar matrizes intrínsecas durante cv2.stereoCalibrate (fix_intrinsic=False).",
    )
    group_mode.add_argument(
        "--left-intrinsics",
        type=str,
        default=None,
        help=(
            "Caminho do arquivo .npz de intrínsecos independentes da câmera esquerda "
            "(requer também --right-intrinsics; usa CALIB_FIX_INTRINSIC)."
        ),
    )
    group_mode.add_argument(
        "--right-intrinsics",
        type=str,
        default=None,
        help=(
            "Caminho do arquivo .npz de intrínsecos independentes da câmera direita "
            "(requer também --left-intrinsics; usa CALIB_FIX_INTRINSIC)."
        ),
    )
    group_mode.add_argument(
        "--similarity-threshold",
        type=float,
        default=25.0,
        help="Limiar em pixels para alerta de poses excessivamente semelhantes.",
    )

    return parser.parse_args()


def format_matrix_str(matrix: np.ndarray, indent: int = 4) -> str:
    """Formata uma matriz numérica para exibição alinhada no terminal."""
    pad = " " * indent
    lines = []
    for row in matrix:
        row_str = "  ".join(f"{val:12.5f}" for val in row)
        lines.append(f"{pad}[ {row_str} ]")
    return "\n".join(lines)


def calculate_angular_diversity(rvecs: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Calcula estatísticas de diversidade angular das poses a partir dos vetores de rotação.

    Converte rvec em ângulos de Euler (pitch, yaw, roll em graus) e avalia:
    - Faixas [min, max] para cada eixo.
    - Amplitude (range = max - min) em cada eixo.
    - Desvio padrão das orientações angulares.

    Args:
        rvecs: Sequência de vetores de rotação retornados pelo calibrateCamera ou solvePnP.

    Returns:
        Dict com métricas de diversidade angular.
    """
    if not rvecs:
        return {
            "pitch_range": (0.0, 0.0), "pitch_span": 0.0, "pitch_std": 0.0,
            "yaw_range": (0.0, 0.0), "yaw_span": 0.0, "yaw_std": 0.0,
            "roll_range": (0.0, 0.0), "roll_span": 0.0, "roll_std": 0.0,
            "total_tilt_span": 0.0,
        }

    pitches, yaws, rolls, tilts = [], [], [], []

    for rv in rvecs:
        R, _ = cv2.Rodrigues(rv)
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
            yaw = np.degrees(np.arctan2(-R[2, 0], sy))
            roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        else:
            pitch = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
            yaw = np.degrees(np.arctan2(-R[2, 0], sy))
            roll = 0.0

        # Ângulo de inclinação em relação ao eixo óptico Z (0, 0, 1)
        # cos(tilt) = R[2, 2]
        tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))

        pitches.append(pitch)
        yaws.append(yaw)
        rolls.append(roll)
        tilts.append(tilt)

    return {
        "pitch_range": (float(np.min(pitches)), float(np.max(pitches))),
        "pitch_span": float(np.max(pitches) - np.min(pitches)),
        "pitch_std": float(np.std(pitches)),
        "yaw_range": (float(np.min(yaws)), float(np.max(yaws))),
        "yaw_span": float(np.max(yaws) - np.min(yaws)),
        "yaw_std": float(np.std(yaws)),
        "roll_range": (float(np.min(rolls)), float(np.max(rolls))),
        "roll_span": float(np.max(rolls) - np.min(rolls)),
        "roll_std": float(np.std(rolls)),
        "tilt_range": (float(np.min(tilts)), float(np.max(tilts))),
        "tilt_span": float(np.max(tilts) - np.min(tilts)),
    }


def evaluate_holdout_set(
    calib: StereoCalibrationResult,
    holdout_obj_pts: List[np.ndarray],
    holdout_img_pts_l: List[np.ndarray],
    holdout_img_pts_r: List[np.ndarray],
    holdout_pair_ids: List[str],
) -> Dict[str, Any]:
    """Avalia o desempenho de generalização da calibração em um conjunto holdout de poses reservadas.

    Calcula:
    - RMS de reprojeção monocular na câmera esquerda e direita via solvePnP.
    - Erro epipolar corrigido (undistortPoints P=K) nos pares holdout.

    Args:
        calib: Calibração candidata.
        holdout_obj_pts: Pontos 3D do tabuleiro nos pares holdout.
        holdout_img_pts_l: Cantos na imagem esquerda dos pares holdout.
        holdout_img_pts_r: Cantos na imagem direita dos pares holdout.
        holdout_pair_ids: Identificadores dos pares holdout.

    Returns:
        Dict com métricas de generalização.
    """
    if not holdout_obj_pts:
        return {}

    rms_l, per_view_l = compute_monocular_residuals_with_pnp(
        holdout_obj_pts, holdout_img_pts_l, calib.left_camera.camera_matrix, calib.left_camera.dist_coeffs
    )
    rms_r, per_view_r = compute_monocular_residuals_with_pnp(
        holdout_obj_pts, holdout_img_pts_r, calib.right_camera.camera_matrix, calib.right_camera.dist_coeffs
    )

    mean_epi, per_view_epi, stats_epi = compute_epipolar_errors(
        image_points_left=holdout_img_pts_l,
        image_points_right=holdout_img_pts_r,
        F=calib.F,
        K_left=calib.left_camera.camera_matrix,
        D_left=calib.left_camera.dist_coeffs,
        K_right=calib.right_camera.camera_matrix,
        D_right=calib.right_camera.dist_coeffs,
    )

    return {
        "num_holdout": len(holdout_obj_pts),
        "holdout_pair_ids": holdout_pair_ids,
        "holdout_rms_left": rms_l,
        "holdout_rms_right": rms_r,
        "holdout_mean_epipolar": mean_epi,
        "holdout_median_epipolar": stats_epi["median"],
        "holdout_max_epipolar": stats_epi["max"],
        "per_view_epipolar": per_view_epi,
    }


def inspect_saved_calibration(filepath: Path, allow_legacy_pickle: bool = False) -> None:
    """Carrega e exibe detalhadamente os dados de uma calibração persistida."""
    print("=" * 80)
    print(f"INSPEÇÃO DE CALIBRAÇÃO ESTÉREO: {filepath.name}")
    print("=" * 80)

    try:
        calib = StereoCalibrationResult.load(filepath, allow_legacy_pickle=allow_legacy_pickle)
    except Exception as exc:
        print(f"[ERRO] Falha ao carregar calibração: {exc}")
        return

    method_tag = "Corrigido (undistortPoints P=K)" if calib.epipolar_method == "undistorted_pinhole" else "LEGADO (distorcido)"
    reopt_tag = "Sim (Intrínsecos reotimizados conjuntamente)" if calib.reoptimized_intrinsics else "Não (CALIB_FIX_INTRINSIC)"

    print(f"• Versão de Armazenamento: {calib.storage_version}")
    print(f"• Origem dos Intrínsecos:  {calib.intrinsics_source}")
    if calib.left_intrinsics_ref:
        print(f"• Ref. Intrínsecos Esq.:   {calib.left_intrinsics_ref}")
    if calib.right_intrinsics_ref:
        print(f"• Ref. Intrínsecos Dir.:   {calib.right_intrinsics_ref}")
    print(f"• Método Erro Epipolar:    {method_tag}")
    print(f"• Otimização Conjunta:     {reopt_tag}")
    print(f"• Data da Calibração:      {calib.calibration_date}")
    print(f"• Quantidade de Pares:     {calib.num_pairs}")
    print(f"• Resolução Original:      {calib.image_size[0]} × {calib.image_size[1]} pixels")
    print(
        f"• Tabuleiro Configurado:   {calib.chessboard_config.columns} × {calib.chessboard_config.rows} cantos, "
        f"quadrado {calib.chessboard_config.square_size_x * 1000:.1f} × {calib.chessboard_config.square_size_y * 1000:.1f} mm"
    )

    print("\n" + "-" * 80)
    print("MÉTRICAS DE QUALIDADE")
    print("-" * 80)
    if calib.reoptimized_intrinsics and calib.initial_left_rms is not None:
        print(f"• RMS Câmera Esquerda:     {calib.left_camera.rms:.4f} px (Original monocular: {calib.initial_left_rms:.4f} px)")
        print(f"• RMS Câmera Direita:      {calib.right_camera.rms:.4f} px (Original monocular: {calib.initial_right_rms:.4f} px)")
    else:
        print(f"• RMS Câmera Esquerda:     {calib.left_camera.rms:.4f} px (Erro médio: {calib.left_camera.mean_reprojection_error:.4f} px)")
        print(f"• RMS Câmera Direita:      {calib.right_camera.rms:.4f} px (Erro médio: {calib.right_camera.mean_reprojection_error:.4f} px)")
    print(f"• RMS Estéreo Total:       {calib.stereo_rms:.4f} px")
    print(f"• Baseline Físico (||T||): {calib.baseline_cm:.2f} cm ({calib.baseline_meters:.4f} m)")
    print(f"• Erro Epipolar Médio:     {calib.mean_epipolar_error:.4f} px")
    print(f"• Erro Epipolar Mediana:   {calib.median_epipolar_error:.4f} px")
    print(f"• Erro Epipolar P95:       {calib.p95_epipolar_error:.4f} px")
    print(f"• Erro Epipolar Máximo:    {calib.max_epipolar_error:.4f} px")

    print("\n" + "-" * 80)
    print("PARÂMETROS DA CÂMERA ESQUERDA (K1, D1)")
    print("-" * 80)
    fx1, fy1, cx1, cy1 = calib.left_camera.camera_matrix[0, 0], calib.left_camera.camera_matrix[1, 1], calib.left_camera.camera_matrix[0, 2], calib.left_camera.camera_matrix[1, 2]
    print(f"Foco: fx={fx1:.2f} px, fy={fy1:.2f} px | Centro Principal: cx={cx1:.2f} px, cy={cy1:.2f} px")
    print("Matriz Intrínseca K1:")
    print(format_matrix_str(calib.left_camera.camera_matrix))
    print(f"Coeficientes de Distorção D1: {calib.left_camera.dist_coeffs.ravel()}")

    print("\n" + "-" * 80)
    print("PARÂMETROS DA CÂMERA DIREITA (K2, D2)")
    print("-" * 80)
    fx2, fy2, cx2, cy2 = calib.right_camera.camera_matrix[0, 0], calib.right_camera.camera_matrix[1, 1], calib.right_camera.camera_matrix[0, 2], calib.right_camera.camera_matrix[1, 2]
    print(f"Foco: fx={fx2:.2f} px, fy={fy2:.2f} px | Centro Principal: cx={cx2:.2f} px, cy={cy2:.2f} px")
    print("Matriz Intrínseca K2:")
    print(format_matrix_str(calib.right_camera.camera_matrix))
    print(f"Coeficientes de Distorção D2: {calib.right_camera.dist_coeffs.ravel()}")

    print("\n" + "-" * 80)
    print("GEOMETRIA ESTÉREO E POSE RELATIVA")
    print("Convenção: P_right = R * P_left + T")
    print("T representa a posição da origem esquerda expressa no referencial direito.")
    print("-" * 80)
    print("Matriz de Rotação R (3x3):")
    print(format_matrix_str(calib.R))
    print(f"Vetor de Translação T (metros): {calib.T.ravel()}")
    print("Matriz Essencial E:")
    print(format_matrix_str(calib.E))
    print("Matriz Fundamental F:")
    print(format_matrix_str(calib.F))
    print("=" * 80)


def compare_calibrations(filepaths: List[str], allow_legacy_pickle: bool = False) -> None:
    """Compara múltiplos arquivos .npz de calibração exibindo tabela comparativa no terminal."""
    results: List[Tuple[str, StereoCalibrationResult]] = []
    for fp in filepaths:
        path = Path(fp)
        if not path.exists():
            print(f"[AVISO] Arquivo não encontrado: {path}")
            continue
        try:
            res = StereoCalibrationResult.load(path, allow_legacy_pickle=allow_legacy_pickle)
            results.append((path.stem, res))
        except Exception as exc:
            print(f"[ERRO] Falha ao carregar {path}: {exc}")

    if not results:
        print("[ERRO] Nenhuma calibração válida carregada para comparação.")
        return

    print("=" * 110)
    print(f"{'COMPARAÇÃO EXPERIMENTAL DE CALIBRAÇÕES ESTÉREO':^110}")
    print("=" * 110)

    header = f"{'Parâmetro / Métrica':<32} | " + " | ".join(f"{name:<16}" for name, _ in results)
    print(header)
    print("-" * len(header))

    def row(label: str, getter) -> str:
        vals = [getter(res) for _, res in results]
        return f"{label:<32} | " + " | ".join(f"{v:<16}" for v in vals)

    print(row("Versão do Formato", lambda r: r.storage_version))
    print(row("Origem dos Intrínsecos", lambda r: r.intrinsics_source))
    print(row("Método Epipolar", lambda r: "Undistorted" if r.epipolar_method == "undistorted_pinhole" else "LEGADO"))
    print(row("Reotimizar Intrínsecos?", lambda r: "Sim (Conjunta)" if r.reoptimized_intrinsics else "Não (Fixos)"))
    print(row("Quantidade de Pares", lambda r: str(r.num_pairs)))
    print(row("RMS Monocular Esq. (px)", lambda r: f"{r.left_camera.rms:.4f}"))
    print(row("RMS Monocular Dir. (px)", lambda r: f"{r.right_camera.rms:.4f}"))
    print(row("RMS Estéreo (px)", lambda r: f"{r.stereo_rms:.4f}"))
    print(row("Baseline (cm)", lambda r: f"{r.baseline_cm:.2f}"))
    print(row("Erro Epipolar Médio (px)", lambda r: f"{r.mean_epipolar_error:.4f}"))
    print(row("Erro Epipolar Mediana (px)", lambda r: f"{r.median_epipolar_error:.4f}"))
    print(row("Erro Epipolar P95 (px)", lambda r: f"{r.p95_epipolar_error:.4f}"))
    print(row("Erro Epipolar Máx (px)", lambda r: f"{r.max_epipolar_error:.4f}"))
    print(row("Foco Esq fx / fy (px)", lambda r: f"{r.left_camera.camera_matrix[0,0]:.1f} / {r.left_camera.camera_matrix[1,1]:.1f}"))
    print(row("Foco Dir fx / fy (px)", lambda r: f"{r.right_camera.camera_matrix[0,0]:.1f} / {r.right_camera.camera_matrix[1,1]:.1f}"))
    print(row("Centro Óptico Esq cx/cy", lambda r: f"{r.left_camera.camera_matrix[0,2]:.1f} / {r.left_camera.camera_matrix[1,2]:.1f}"))
    print(row("Centro Óptico Dir cx/cy", lambda r: f"{r.right_camera.camera_matrix[0,2]:.1f} / {r.right_camera.camera_matrix[1,2]:.1f}"))
    print(row("k1 distorção Esq", lambda r: f"{r.left_camera.dist_coeffs.ravel()[0]:.4f}"))
    print(row("k1 distorção Dir", lambda r: f"{r.right_camera.dist_coeffs.ravel()[0]:.4f}"))
    print(row("Tx / Ty / Tz (cm)", lambda r: f"{r.T[0,0]*100:.1f}/{r.T[1,0]*100:.1f}/{r.T[2,0]*100:.1f}"))
    print("=" * 110)


def run_experiment_suite(dataset_path: Path, cfg: ChessboardConfig) -> None:
    """Executa os Experimentos A, B, C e D e gera relatório comparativo detalhado."""
    print("=" * 90)
    print(f"{'PACKMEASURE — BATERIA DE EXPERIMENTOS OFFLINE (A, B, C, D)':^90}")
    print("=" * 90)

    saved_pairs = list_saved_calibration_pairs(dataset_path)
    if len(saved_pairs) < 10:
        logger.error("Dataset em %s contém apenas %d pares (mínimo 10 para bateria).", dataset_path, len(saved_pairs))
        return

    # 1. Detecção em todos os pares
    all_objp = cfg.generate_object_points()
    all_pairs_data: Dict[str, Any] = {}
    valid_ids: List[str] = []

    print(f"• Processando detecção de cantos nos {len(saved_pairs)} pares...")
    img_size: Optional[Tuple[int, int]] = None

    for item in saved_pairs:
        pid = item["pair_id"]
        l_img = cv2.imread(str(item["left_path"]))
        r_img = cv2.imread(str(item["right_path"]))
        if l_img is None or r_img is None:
            continue
        if img_size is None:
            img_size = (l_img.shape[1], l_img.shape[0])

        s_res = detect_stereo_corners(l_img, r_img, config=cfg, pair_id=pid, prefer_sb=True, annotate=False)
        if s_res.is_valid and s_res.left.corners is not None and s_res.right.corners is not None:
            valid_ids.append(pid)
            all_pairs_data[pid] = {
                "objp": all_objp.copy(),
                "corners_l": s_res.left.corners,
                "corners_r": s_res.right.corners,
            }

    print(f"• Total de pares válidos detectados: {len(valid_ids)}")
    if img_size is None:
        return

    # Conjunto de Poses de Referência (3 pares com variações representativas de ângulo e enquadramento)
    # Nota Metodológica: Como essas poses participam do ajuste nos Experimentos A, B, C e D,
    # esta métrica representa o resíduo de ajuste no subconjunto de referência, e NÃO um teste cego.
    ref_ids = [
        "calib_20261128_202801_637",
        "calib_20261128_203031_359",
        "calib_20261128_203536_224",
    ]
    ref_present = [pid for pid in ref_ids if pid in all_pairs_data]
    print(f"• Poses de referência para análise de resíduos ({len(ref_present)} pares): {ref_present}")

    ref_obj = [all_pairs_data[pid]["objp"] for pid in ref_present]
    ref_l = [all_pairs_data[pid]["corners_l"] for pid in ref_present]
    ref_r = [all_pairs_data[pid]["corners_r"] for pid in ref_present]

    # Pares candidatos a exclusão com base na análise de resíduos:
    # Par 17: calib_20261128_203439_790 (maior erro epipolar 1.534 px, erro monocular esq 2.204 px)
    # Par 18: calib_20261128_203445_306 (maior erro monocular esq 2.517 px, erro dir 1.594 px)
    # Par 24: calib_20261128_203553_507 (erro monocular esq 2.113 px, dir 2.069 px)
    # Par 25: calib_20261128_203556_319 (erro monocular esq 2.107 px, dir 2.156 px)
    outliers_b = ["calib_20261128_203439_790", "calib_20261128_203445_306"]
    outliers_c = outliers_b + ["calib_20261128_203553_507", "calib_20261128_203556_319"]

    exp_configs = [
        {
            "name": "Experimento A (Referência Corrigida)",
            "file": "data/calibration/experiment_A.npz",
            "exclude": [],
            "reopt": False,
            "desc": "Todos os 26 pares, CALIB_FIX_INTRINSIC, erro epipolar corrigido.",
        },
        {
            "name": "Experimento B (Refinamento Moderado)",
            "file": "data/calibration/experiment_B.npz",
            "exclude": outliers_b,
            "reopt": False,
            "desc": "Exclusão de 2 pares com resíduos extremos (#17 e #18), mantendo poses inclinadas.",
        },
        {
            "name": "Experimento C (Refinamento Adicional)",
            "file": "data/calibration/experiment_C.npz",
            "exclude": outliers_c,
            "reopt": False,
            "desc": "Exclusão de 4 pares com resíduos elevados (#17, #18, #24, #25).",
        },
        {
            "name": "Experimento D (Otimização Conjunta)",
            "file": "data/calibration/experiment_D.npz",
            "exclude": outliers_b,
            "reopt": True,
            "desc": "Reotimização conjunta de intrínsecos no subconjunto de 24 pares (fix_intrinsic=False).",
        },
    ]

    exp_results = []

    for cfg_item in exp_configs:
        print("\n" + "-" * 90)
        print(f"Executando: {cfg_item['name']}")
        print(f"Descrição: {cfg_item['desc']}")

        train_ids = [pid for pid in valid_ids if pid not in cfg_item["exclude"]]
        train_obj = [all_pairs_data[pid]["objp"] for pid in train_ids]
        train_l = [all_pairs_data[pid]["corners_l"] for pid in train_ids]
        train_r = [all_pairs_data[pid]["corners_r"] for pid in train_ids]

        calib = calibrate_stereo_system(
            object_points=train_obj,
            image_points_left=train_l,
            image_points_right=train_r,
            image_size=img_size,
            chessboard_config=cfg,
            pair_ids=train_ids,
            fix_intrinsic=not cfg_item["reopt"],
        )

        # Salva em arquivo separado
        calib.save(cfg_item["file"])

        # Avaliação de diversidade angular das poses do treino
        ang_div = calculate_angular_diversity(calib.left_camera.rvecs)

        # Avaliação nos pares de referência
        ref_metrics = evaluate_holdout_set(calib, ref_obj, ref_l, ref_r, ref_present)

        exp_results.append({
            "config": cfg_item,
            "calib": calib,
            "ang_div": ang_div,
            "ref_metrics": ref_metrics,
            "train_ids": train_ids,
        })

        print(
            f"-> Pares: {len(train_ids)} | RMS Esq: {calib.left_camera.rms:.3f} px | "
            f"RMS Dir: {calib.right_camera.rms:.3f} px | RMS Estéreo: {calib.stereo_rms:.3f} px | "
            f"Baseline: {calib.baseline_cm:.2f} cm | Erro Epipolar: {calib.mean_epipolar_error:.3f} px"
        )
        print(
            f"   Diversidade Angular: Pitch span={ang_div['pitch_span']:.1f}°, "
            f"Yaw span={ang_div['yaw_span']:.1f}°, Roll span={ang_div['roll_span']:.1f}°"
        )
        if ref_metrics:
            print(
                f"   Resíduos nas Poses de Referência ({ref_metrics['num_holdout']} pares): "
                f"RMS Esq={ref_metrics['holdout_rms_left']:.3f} px, "
                f"RMS Dir={ref_metrics['holdout_rms_right']:.3f} px, "
                f"Epipolar Médio={ref_metrics['holdout_mean_epipolar']:.3f} px"
            )

    # Exibição da comparação tabular
    file_list = [c["file"] for c in exp_configs]
    compare_calibrations(file_list)


def run_diagnostics(args: argparse.Namespace) -> int:
    """Fluxo principal de validação e calibração offline."""
    # 1. Modo de inspeção direta
    if args.inspect:
        inspect_saved_calibration(Path(args.inspect), allow_legacy_pickle=args.allow_legacy_pickle)
        return 0

    # 2. Modo de comparação de calibrações existentes
    if args.compare:
        compare_calibrations(args.compare, allow_legacy_pickle=args.allow_legacy_pickle)
        return 0

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error("Diretório de dataset não encontrado: %s", dataset_path)
        return 1

    # Configuração do padrão do tabuleiro
    sq_x = (args.square_size_x if args.square_size_x is not None else args.square_size) / 1000.0
    sq_y = (args.square_size_y if args.square_size_y is not None else args.square_size) / 1000.0
    cfg = ChessboardConfig(
        columns=args.cols,
        rows=args.rows,
        square_size_x=sq_x,
        square_size_y=sq_y,
    )

    # 3. Bateria completa de experimentos A, B, C e D
    if args.run_experiments:
        run_experiment_suite(dataset_path, cfg)
        return 0

    print("=" * 80)
    print("PACKMEASURE — DIAGNÓSTICO E CALIBRAÇÃO ESTÉREO OFFLINE")
    print("=" * 80)
    print(f"• Diretório de pares: {dataset_path.resolve()}")
    print(
        f"• Tabuleiro:          {cfg.columns} × {cfg.rows} cantos internos ({cfg.total_corners} pontos), "
        f"quadrado {cfg.square_size_x * 1000:.2f} × {cfg.square_size_y * 1000:.2f} mm"
    )

    saved_pairs = list_saved_calibration_pairs(dataset_path)
    if not saved_pairs:
        logger.error("Nenhum par estéreo encontrado em %s no formato *_left.png e *_right.png.", dataset_path)
        return 1

    print(f"• Total de pares no diretório: {len(saved_pairs)}")

    # Filtros de exclusão e seleção
    exclude_set = set(args.exclude or [])
    select_set = set(args.select or [])
    holdout_set = set(args.holdout or [])

    if exclude_set:
        print(f"• Pares excluídos do treino: {sorted(list(exclude_set))}")
    if select_set:
        print(f"• Pares selecionados para o treino: {sorted(list(select_set))}")
    if holdout_set:
        print(f"• Pares reservados para Holdout: {sorted(list(holdout_set))}")

    print("-" * 80)

    valid_pair_ids: List[str] = []
    valid_corners_left: List[np.ndarray] = []
    valid_corners_right: List[np.ndarray] = []
    image_size: Optional[Tuple[int, int]] = None

    holdout_ids: List[str] = []
    holdout_corners_l: List[np.ndarray] = []
    holdout_corners_r: List[np.ndarray] = []

    annotated_dir = dataset_path / "annotated"
    if args.export_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'#':<3} | {'ID do Par':<28} | {'Esq':<5} | {'Dir':<5} | {'Destino':<12} | {'Status'}")
    print("-" * 80)

    for idx, item in enumerate(saved_pairs, start=1):
        pid = item["pair_id"]
        l_img = cv2.imread(str(item["left_path"]))
        r_img = cv2.imread(str(item["right_path"]))

        if l_img is None or r_img is None:
            print(f"{idx:<3} | {pid:<28} | {'ERRO':<5} | {'ERRO':<5} | {'Nenhum':<12} | [FALHA ARQUIVO]")
            continue

        if image_size is None:
            image_size = (l_img.shape[1], l_img.shape[0])

        res = detect_stereo_corners(
            l_img,
            r_img,
            config=cfg,
            pair_id=pid,
            prefer_sb=True,
            annotate=args.export_annotated,
        )

        esq_ok = "OK" if res.left.found else "FALHA"
        dir_ok = "OK" if res.right.found else "FALHA"

        if res.is_valid and res.left.corners is not None and res.right.corners is not None:
            # Roteia para holdout, excluído ou treino
            if pid in holdout_set:
                target = "Holdout"
                holdout_ids.append(pid)
                holdout_corners_l.append(res.left.corners)
                holdout_corners_r.append(res.right.corners)
            elif (exclude_set and pid in exclude_set) or (select_set and pid not in select_set):
                target = "Excluído"
            else:
                target = "Treino"
                valid_pair_ids.append(pid)
                valid_corners_left.append(res.left.corners)
                valid_corners_right.append(res.right.corners)

            print(f"{idx:<3} | {pid:<28} | {esq_ok:<5} | {dir_ok:<5} | {target:<12} | [APROVADO]")

            if args.export_annotated and res.left.annotated_image is not None and res.right.annotated_image is not None:
                cv2.imwrite(str(annotated_dir / f"{pid}_annotated_left.png"), res.left.annotated_image)
                cv2.imwrite(str(annotated_dir / f"{pid}_annotated_right.png"), res.right.annotated_image)
        else:
            reason = res.rejection_reason or "Incompleto"
            print(f"{idx:<3} | {pid:<28} | {esq_ok:<5} | {dir_ok:<5} | {'Descartado':<12} | [REJEITADO: {reason[:16]}]")

    print("-" * 80)
    print(f"Resumo da detecção: {len(valid_pair_ids)} no treino, {len(holdout_ids)} no holdout.")

    if args.detect_only:
        print("\nModo --detect-only concluído com sucesso.")
        return 0

    if len(valid_pair_ids) < 3:
        logger.error("Quantidade de pares válidos para treino (%d) insuficiente (mínimo 3).", len(valid_pair_ids))
        return 1

    if image_size is None:
        return 1

    # Validação prévia de intrínsecos externos (se fornecidos)
    left_ext_intrinsics: Optional[IntrinsicsCalibration] = None
    right_ext_intrinsics: Optional[IntrinsicsCalibration] = None
    if bool(args.left_intrinsics) != bool(args.right_intrinsics):
        logger.error(
            "Forneça ambos --left-intrinsics e --right-intrinsics simultaneamente, ou omita ambos."
        )
        return 1
    if args.left_intrinsics and args.right_intrinsics:
        if args.reoptimize_intrinsics:
            logger.error(
                "Não é permitido combinar --reoptimize-intrinsics com --left-intrinsics/--right-intrinsics. "
                "Com intrínsecos independentes, o estéreo usa estritamente CALIB_FIX_INTRINSIC."
            )
            return 1
        try:
            left_ext_intrinsics = IntrinsicsCalibration.load(args.left_intrinsics)
            right_ext_intrinsics = IntrinsicsCalibration.load(args.right_intrinsics)
        except Exception as exc:
            logger.error("Falha ao carregar intrínsecos externos: %s", exc)
            return 1

    # Executa a calibração
    if left_ext_intrinsics is not None and right_ext_intrinsics is not None:
        print("\nExecutando calibração estéreo com intrínsecos independentes (CALIB_FIX_INTRINSIC)...")
        print(f"  - Intrínsecos Esq.: {args.left_intrinsics} (RMS treino={left_ext_intrinsics.rms:.4f} px)")
        print(f"  - Intrínsecos Dir.: {args.right_intrinsics} (RMS treino={right_ext_intrinsics.rms:.4f} px)")
    else:
        print(f"\nExecutando otimização matemática (reoptimize_intrinsics={args.reoptimize_intrinsics})...")
    objp = cfg.generate_object_points()
    object_points_list = [objp.copy() for _ in range(len(valid_pair_ids))]

    try:
        calib_result = calibrate_stereo_system(
            object_points=object_points_list,
            image_points_left=valid_corners_left,
            image_points_right=valid_corners_right,
            image_size=image_size,
            chessboard_config=cfg,
            pair_ids=valid_pair_ids,
            fix_intrinsic=not args.reoptimize_intrinsics,
            left_intrinsics=left_ext_intrinsics,
            right_intrinsics=right_ext_intrinsics,
        )
    except Exception as exc:
        logger.error("Erro durante o processo de calibração: %s", exc)
        return 1

    # Diversidade angular
    ang_div = calculate_angular_diversity(calib_result.left_camera.rvecs)

    # Exibição de Métricas
    print("\n" + "=" * 80)
    print("MÉTRICAS DA CALIBRAÇÃO ESTIMADA")
    print("=" * 80)
    print(f"• Origem dos Intrínsecos:  {calib_result.intrinsics_source}")
    print(f"• RMS Câmera Esquerda:     {calib_result.left_camera.rms:.4f} px")
    print(f"• RMS Câmera Direita:      {calib_result.right_camera.rms:.4f} px")
    print(f"• RMS Estéreo Total:       {calib_result.stereo_rms:.4f} px")
    print(f"• Baseline Físico (||T||): {calib_result.baseline_cm:.2f} cm ({calib_result.baseline_meters:.4f} m)")
    print(f"• Erro Epipolar Médio:     {calib_result.mean_epipolar_error:.4f} px")
    print(f"• Erro Epipolar Mediana:   {calib_result.median_epipolar_error:.4f} px")
    print(f"• Erro Epipolar P95:       {calib_result.p95_epipolar_error:.4f} px")
    print(f"• Erro Epipolar Máximo:    {calib_result.max_epipolar_error:.4f} px")

    print("\nDiversidade Angular das Poses:")
    print(f"  - Pitch: [{ang_div['pitch_range'][0]:.1f}°, {ang_div['pitch_range'][1]:.1f}°] (amplitude: {ang_div['pitch_span']:.1f}°)")
    print(f"  - Yaw:   [{ang_div['yaw_range'][0]:.1f}°, {ang_div['yaw_range'][1]:.1f}°] (amplitude: {ang_div['yaw_span']:.1f}°)")
    print(f"  - Roll:  [{ang_div['roll_range'][0]:.1f}°, {ang_div['roll_range'][1]:.1f}°] (amplitude: {ang_div['roll_span']:.1f}°)")

    # Avaliação no Holdout se existir
    if holdout_ids:
        holdout_obj = [objp.copy() for _ in range(len(holdout_ids))]
        h_metrics = evaluate_holdout_set(
            calib_result, holdout_obj, holdout_corners_l, holdout_corners_r, holdout_ids
        )
        print("\n" + "-" * 80)
        print(f"AVALIAÇÃO DE GENERALIZAÇÃO NO CONJUNTO HOLDOUT ({len(holdout_ids)} POSES RESERVADAS)")
        print("-" * 80)
        print(f"• RMS Monocular Holdout Esq: {h_metrics['holdout_rms_left']:.4f} px")
        print(f"• RMS Monocular Holdout Dir: {h_metrics['holdout_rms_right']:.4f} px")
        print(f"• Erro Epipolar Médio:       {h_metrics['holdout_mean_epipolar']:.4f} px")
        print(f"• Erro Epipolar Mediana:     {h_metrics['holdout_median_epipolar']:.4f} px")
        print(f"• Erro Epipolar Máximo:      {h_metrics['holdout_max_epipolar']:.4f} px")

    # Resíduos por captura
    print("\n" + "-" * 80)
    print("RESÍDUOS POR CAPTURA (TREINO)")
    print("-" * 80)
    print(f"{'#':<3} | {'ID do Par':<28} | {'Reproj Esq':<12} | {'Reproj Dir':<12} | {'Erro Epipolar':<14} | {'Status'}")
    print("-" * 80)

    epi_mean = calib_result.mean_epipolar_error
    epi_std = float(np.std(calib_result.per_view_epipolar_errors)) if calib_result.per_view_epipolar_errors else 0.0
    threshold_outlier = epi_mean + 1.5 * epi_std if epi_std > 0 else 1.2

    for i, pid in enumerate(valid_pair_ids, start=1):
        err_l = calib_result.left_camera.per_view_reprojection_errors[i - 1]
        err_r = calib_result.right_camera.per_view_reprojection_errors[i - 1]
        err_epi = calib_result.per_view_epipolar_errors[i - 1]
        is_outlier = err_epi > threshold_outlier or err_l > 1.4 or err_r > 1.4
        flag = "[OUTLIER?]" if is_outlier else "OK"
        print(f"{i:<3} | {pid:<28} | {err_l:8.4f} px   | {err_r:8.4f} px   | {err_epi:9.4f} px    | {flag}")

    # Gravação
    output_path = Path(args.output)
    saved_file = calib_result.save(output_path)
    print(f"\n[SUCESSO] Calibração persistida em: {saved_file}")
    print("=" * 80)

    return 0


def main() -> None:
    """Ponto de entrada do script."""
    args = parse_arguments()
    sys.exit(run_diagnostics(args))


if __name__ == "__main__":
    main()
