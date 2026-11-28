#!/usr/bin/env python3
"""Script de diagnóstico e validação offline da calibração estéreo do PackMeasure.

Permite:
1. Validar a detecção de cantos do padrão de xadrez em pares salvos em disco.
2. Executar a calibração individual (Zhang) e estéreo (CALIB_FIX_INTRINSIC).
3. Exibir métricas de qualidade (RMS, erros de reprojeção, erro epipolar, baseline).
4. Identificar potenciais outliers e desvios de pose.
5. Exportar os parâmetros calculados em arquivo .npz e imagens anotadas.
6. Inspecionar e validar arquivos de calibração .npz já existentes.

Uso:
    python scripts/diagnose_calibration.py --dataset data/calibration/pairs/
    python scripts/diagnose_calibration.py --detect-only
    python scripts/diagnose_calibration.py --inspect data/calibration/stereo_calibration.npz
    python scripts/diagnose_calibration.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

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
    StereoCalibrationResult,
    StereoCornerResult,
    calibrate_stereo_system,
    check_pose_similarity,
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
        description="Diagnóstico e calibração estéreo offline do PackMeasure.",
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
        "--export-annotated",
        action="store_true",
        help="Salva as imagens com os cantos detectados desenhados em <dataset>/annotated/.",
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

    group_mode = parser.add_argument_group("Modo de Execução")
    group_mode.add_argument(
        "--detect-only",
        action="store_true",
        help="Executa apenas a detecção e correspondência de cantos, sem rodar a otimização.",
    )
    group_mode.add_argument(
        "--no-fix-intrinsic",
        action="store_true",
        help="Permite reotimizar matrizes intrínsecas durante cv2.stereoCalibrate (padrão é fixar).",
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


def inspect_saved_calibration(filepath: Path) -> None:
    """Carrega e exibe detalhadamente os dados de uma calibração persistida."""
    print("=" * 80)
    print(f"INSPEÇÃO DE CALIBRAÇÃO ESTÉREO: {filepath}")
    print("=" * 80)

    try:
        calib = StereoCalibrationResult.load(filepath)
    except Exception as exc:
        print(f"[ERRO] Falha ao carregar calibração: {exc}")
        return

    print(f"• Versão de Armazenamento: {calib.storage_version}")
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
    print(f"• RMS Câmera Esquerda:     {calib.left_camera.rms:.4f} px (Erro médio: {calib.left_camera.mean_reprojection_error:.4f} px)")
    print(f"• RMS Câmera Direita:      {calib.right_camera.rms:.4f} px (Erro médio: {calib.right_camera.mean_reprojection_error:.4f} px)")
    print(f"• RMS Estéreo Total:       {calib.stereo_rms:.4f} px")
    print(f"• Baseline Físico (||T||): {calib.baseline_cm:.2f} cm ({calib.baseline_meters:.4f} m)")
    print(f"• Erro Epipolar Médio:     {calib.mean_epipolar_error:.4f} px")

    print("\n" + "-" * 80)
    print("PARÂMETROS DA CÂMERA ESQUERDA (K1, D1)")
    print("-" * 80)
    print("Matriz Intrínseca K1:")
    print(format_matrix_str(calib.left_camera.camera_matrix))
    print(f"Coeficientes de Distorção D1: {calib.left_camera.dist_coeffs.ravel()}")

    print("\n" + "-" * 80)
    print("PARÂMETROS DA CÂMERA DIREITA (K2, D2)")
    print("-" * 80)
    print("Matriz Intrínseca K2:")
    print(format_matrix_str(calib.right_camera.camera_matrix))
    print(f"Coeficientes de Distorção D2: {calib.right_camera.dist_coeffs.ravel()}")

    print("\n" + "-" * 80)
    print("GEOMETRIA ESTÉREO E POSE RELATIVA (P_dir = R * P_esq + T)")
    print("-" * 80)
    print("Matriz de Rotação R (3x3):")
    print(format_matrix_str(calib.R))
    print(f"Vetor de Translação T (metros): {calib.T.ravel()}")
    print("Matriz Essencial E:")
    print(format_matrix_str(calib.E))
    print("Matriz Fundamental F:")
    print(format_matrix_str(calib.F))
    print("=" * 80)


def run_diagnostics(args: argparse.Namespace) -> int:
    """Fluxo principal de validação e calibração offline."""
    # Se modo de inspeção foi ativado
    if args.inspect:
        inspect_saved_calibration(Path(args.inspect))
        return 0

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error("Diretório de dataset não encontrado: %s", dataset_path)
        return 1

    # Configuração do tabuleiro
    sq_x = (args.square_size_x if args.square_size_x is not None else args.square_size) / 1000.0
    sq_y = (args.square_size_y if args.square_size_y is not None else args.square_size) / 1000.0
    cfg = ChessboardConfig(
        columns=args.cols,
        rows=args.rows,
        square_size_x=sq_x,
        square_size_y=sq_y,
    )

    print("=" * 80)
    print("PACKMEASURE — DIAGNÓSTICO E CALIBRAÇÃO ESTÉREO")
    print("=" * 80)
    print(f"• Diretório de pares: {dataset_path.resolve()}")
    print(
        f"• Tabuleiro:          {cfg.columns} × {cfg.rows} cantos internos ({cfg.total_corners} pontos), "
        f"quadrado {cfg.square_size_x * 1000:.2f} × {cfg.square_size_y * 1000:.2f} mm"
    )

    saved_pairs = list_saved_calibration_pairs(dataset_path)
    if not saved_pairs:
        logger.error(
            "Nenhum par estéreo encontrado em %s no formato *_left.png e *_right.png.",
            dataset_path,
        )
        return 1

    print(f"• Total de pares no diretório: {len(saved_pairs)}")
    print("-" * 80)

    # 1. Detecção dos cantos em todos os pares
    valid_pair_ids: List[str] = []
    valid_corners_left: List[np.ndarray] = []
    valid_corners_right: List[np.ndarray] = []
    image_size: Optional[Tuple[int, int]] = None

    annotated_dir = dataset_path / "annotated"
    if args.export_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'#':<3} | {'ID do Par':<28} | {'Esq':<6} | {'Dir':<6} | {'Validação':<20} | {'Status'}")
    print("-" * 80)

    for idx, item in enumerate(saved_pairs, start=1):
        pid = item["pair_id"]
        l_img = cv2.imread(str(item["left_path"]))
        r_img = cv2.imread(str(item["right_path"]))

        if l_img is None or r_img is None:
            print(f"{idx:<3} | {pid:<28} | {'ERRO':<6} | {'ERRO':<6} | {'Falha leitura arquivo':<20} | [REJEITADO]")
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
            # Verifica similaridade com poses já aprovadas
            sim_idx = check_pose_similarity(
                res.left.corners, valid_corners_left, threshold_px=args.similarity_threshold
            )
            sim_warn = f" (Similar #{sim_idx + 1})" if sim_idx is not None else ""

            valid_pair_ids.append(pid)
            valid_corners_left.append(res.left.corners)
            valid_corners_right.append(res.right.corners)

            print(f"{idx:<3} | {pid:<28} | {esq_ok:<6} | {dir_ok:<6} | {'Correspondente':<20} | [APROVADO]{sim_warn}")

            if args.export_annotated and res.left.annotated_image is not None and res.right.annotated_image is not None:
                cv2.imwrite(str(annotated_dir / f"{pid}_annotated_left.png"), res.left.annotated_image)
                cv2.imwrite(str(annotated_dir / f"{pid}_annotated_right.png"), res.right.annotated_image)
        else:
            reason = res.rejection_reason or "Incompleto"
            print(f"{idx:<3} | {pid:<28} | {esq_ok:<6} | {dir_ok:<6} | {reason[:20]:<20} | [REJEITADO]")

    print("-" * 80)
    print(f"Resumo da detecção: {len(valid_pair_ids)} de {len(saved_pairs)} pares aprovados.")

    if args.detect_only:
        print("\nModo --detect-only concluído com sucesso.")
        return 0

    if len(valid_pair_ids) < 3:
        logger.error(
            "Quantidade de pares válidos (%d) insuficiente para calibração (mínimo 3).",
            len(valid_pair_ids),
        )
        return 1

    if image_size is None:
        logger.error("Não foi possível inferir a resolução das imagens.")
        return 1

    # 2. Executa Calibração Individual e Estéreo
    print("\nExecutando otimização matemática (calibração individual e estéreo)...")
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
            fix_intrinsic=not args.no_fix_intrinsic,
        )
    except Exception as exc:
        logger.error("Erro durante o processo de calibração: %s", exc)
        return 1

    # 3. Exibe Resultados e Métricas
    print("\n" + "=" * 80)
    print("MÉTRICAS DA CALIBRAÇÃO ESTIMADA")
    print("=" * 80)
    print(f"• RMS Câmera Esquerda:     {calib_result.left_camera.rms:.4f} px")
    print(f"• RMS Câmera Direita:      {calib_result.right_camera.rms:.4f} px")
    print(f"• RMS Estéreo Total:       {calib_result.stereo_rms:.4f} px")
    print(f"• Baseline Físico (||T||): {calib_result.baseline_cm:.2f} cm ({calib_result.baseline_meters:.4f} m)")
    print(f"• Erro Epipolar Médio:     {calib_result.mean_epipolar_error:.4f} px")

    # Avaliação de qualidade por referências técnicas
    print("\nAvaliação Qualitativa:")
    if calib_result.stereo_rms < 0.6:
        print("  [EXCELENTE] RMS estéreo abaixo de 0.60 px.")
    elif calib_result.stereo_rms < 1.0:
        print("  [BOM/ACEITÁVEL] RMS estéreo abaixo de 1.00 px.")
    else:
        print("  [ATENÇÃO] RMS estéreo acima de 1.00 px. Recomenda-se revisar poses ou iluminação.")

    if calib_result.mean_epipolar_error < 0.8:
        print("  [EXCELENTE] Erro epipolar médio consistente e abaixo de 0.80 px.")
    else:
        print("  [ATENÇÃO] Erro epipolar médio elevado (> 0.80 px). Verifique rigidez do suporte.")

    # Tabela de erros individuais por imagem para identificar outliers
    print("\n" + "-" * 80)
    print("AVALIAÇÃO DE RESÍDUOS POR CAPTURA (IDENTIFICAÇÃO DE OUTLIERS)")
    print("-" * 80)
    print(f"{'#':<3} | {'ID do Par':<28} | {'Reproj Esq':<12} | {'Reproj Dir':<12} | {'Erro Epipolar':<14} | {'Status'}")
    print("-" * 80)

    # Identificação estatística de outliers (> média + 1.5 * std)
    epi_mean = calib_result.mean_epipolar_error
    epi_std = float(np.std(calib_result.per_view_epipolar_errors))
    epi_thresh = epi_mean + 1.5 * epi_std if epi_std > 0 else 1.0

    for i, pid in enumerate(valid_pair_ids, start=1):
        err_l = calib_result.left_camera.per_view_reprojection_errors[i - 1]
        err_r = calib_result.right_camera.per_view_reprojection_errors[i - 1]
        err_epi = calib_result.per_view_epipolar_errors[i - 1]

        is_outlier = err_epi > epi_thresh or err_l > 1.2 or err_r > 1.2
        flag = "[OUTLIER?]" if is_outlier else "OK"
        print(f"{i:<3} | {pid:<28} | {err_l:8.4f} px   | {err_r:8.4f} px   | {err_epi:9.4f} px    | {flag}")

    # Exibição de matrizes
    print("\n" + "-" * 80)
    print("PARÂMETROS GEOMÉTRICOS ESTIMADOS")
    print("-" * 80)
    print("K1 (Esquerda):")
    print(format_matrix_str(calib_result.left_camera.camera_matrix))
    print(f"D1 (Esquerda): {calib_result.left_camera.dist_coeffs.ravel()}")
    print("\nK2 (Direita):")
    print(format_matrix_str(calib_result.right_camera.camera_matrix))
    print(f"D2 (Direita): {calib_result.right_camera.dist_coeffs.ravel()}")
    print("\nMatriz de Rotação Relativa R:")
    print(format_matrix_str(calib_result.R))
    print(f"\nVetor de Translação T (metros): {calib_result.T.ravel()}")

    # 4. Gravação em disco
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
