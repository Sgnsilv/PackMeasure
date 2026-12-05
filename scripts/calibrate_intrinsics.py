#!/usr/bin/env python3
"""Script de calibração intrínseca independente por câmera (PackMeasure).

Executa `calibrate_intrinsics` sobre uma pasta de imagens monoculares, gera o
arquivo `.npz` (estritamente sem pickle), grava um relatório detalhado em JSON
e imprime um resumo completo de diagnósticos no terminal.

Uso:
    python scripts/calibrate_intrinsics.py \\
        --images data/calibration/intrinsics/left/images \\
        --camera left --cols 9 --rows 6 --square-mm 24.0 \\
        --holdout 0.2 --seed 42 \\
        --focus-note "webcam focus_absolute=30, autofoco off" \\
        --out data/calibration/intrinsics/left/intrinsics_left.npz
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Adiciona o diretório raiz ao path para importar src
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import (
    ChessboardConfig,
    IntrinsicsCalibration,
    calibrate_intrinsics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("calibrate_intrinsics")


def parse_arguments() -> argparse.Namespace:
    """Configura e analisa os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Calibração intrínseca monocular independente por câmera (PackMeasure).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    group_in = parser.add_argument_group("Entrada e Câmera")
    group_in.add_argument(
        "--images",
        type=str,
        required=True,
        help="Diretório contendo as imagens monoculares da câmera.",
    )
    group_in.add_argument(
        "--glob",
        type=str,
        default="*.png",
        help="Padrão glob para selecionar arquivos de imagem dentro de --images (ex: '*.png', '*_left.png').",
    )
    group_in.add_argument(
        "--camera",
        type=str,
        required=True,
        choices=["left", "right"],
        help="Identificador lógico da câmera ('left' ou 'right').",
    )
    group_in.add_argument(
        "--focus-note",
        type=str,
        default="",
        help=(
            "Nota livre sobre o estado do foco na captura. "
            "Se omitida e existir metadata.json em --images, usa o valor registrado lá."
        ),
    )
    group_in.add_argument(
        "--device-description",
        type=str,
        default="",
        help=(
            "Descrição livre do dispositivo físico/virtual. "
            "Se omitida e existir metadata.json em --images, usa o valor registrado lá."
        ),
    )

    group_board = parser.add_argument_group("Padrão do Tabuleiro")
    group_board.add_argument(
        "--cols",
        type=int,
        default=9,
        help="Quantidade de cantos internos horizontais.",
    )
    group_board.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Quantidade de cantos internos verticais.",
    )
    group_board.add_argument(
        "--square-mm",
        type=float,
        default=24.0,
        help="Tamanho do lado do quadrado do tabuleiro em milímetros.",
    )
    group_board.add_argument(
        "--square-mm-x",
        type=float,
        default=None,
        help="Tamanho do lado em X (mm) caso distinto de Y. Sobrescreve --square-mm.",
    )
    group_board.add_argument(
        "--square-mm-y",
        type=float,
        default=None,
        help="Tamanho do lado em Y (mm) caso distinto de X. Sobrescreve --square-mm.",
    )

    group_calib = parser.add_argument_group("Holdout, Filtragem e Cobertura")
    group_calib.add_argument(
        "--holdout",
        type=float,
        default=0.2,
        help="Fração de poses válidas (após filtro de duplicatas) reservada para holdout (0.0 desabilita).",
    )
    group_calib.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente aleatória fixa para separação reprodutível do conjunto holdout.",
    )
    group_calib.add_argument(
        "--similarity-threshold",
        type=float,
        default=20.0,
        help="Limiar em pixels para descarte automático de poses quase duplicadas (0 desabilita).",
    )
    group_calib.add_argument(
        "--grid-cols",
        type=int,
        default=8,
        help="Número de colunas da grade usada no cálculo de cobertura espacial.",
    )
    group_calib.add_argument(
        "--grid-rows",
        type=int,
        default=6,
        help="Número de linhas da grade usada no cálculo de cobertura espacial.",
    )

    group_out = parser.add_argument_group("Arquivos de Saída")
    group_out.add_argument(
        "--out",
        type=str,
        default=None,
        help=(
            "Caminho do arquivo .npz de saída. "
            "Se omitido, usa data/calibration/intrinsics/<camera>/intrinsics_<camera>.npz."
        ),
    )
    group_out.add_argument(
        "--report-json",
        type=str,
        default=None,
        help=(
            "Caminho do relatório JSON detalhado. "
            "Se omitido, salva ao lado do .npz como <stem>_report.json."
        ),
    )

    return parser.parse_args()


def load_capture_metadata(images_dir: Path) -> Dict[str, Any]:
    """Lê metadata.json da pasta de captura se existir."""
    meta_path = images_dir / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Não foi possível ler %s: %s", meta_path, exc)
        return {}


def print_summary(
    result: IntrinsicsCalibration,
    total_input_images: int,
    npz_path: Path,
    json_path: Path,
) -> None:
    """Imprime resumo estruturado da calibração intrínseca no terminal."""
    fx, fy = float(result.K[0, 0]), float(result.K[1, 1])
    cx, cy = float(result.K[0, 2]), float(result.K[1, 2])
    dx, dy = result.principal_point_offset_px
    std_map = result.get_std_deviations_dict()

    print("=" * 84)
    print(f"RESUMO DA CALIBRAÇÃO INTRÍNSECA INDEPENDENTE — CÂMERA {result.camera_id.upper()}")
    print("=" * 84)
    print(f"• Dispositivo:        {result.device_description or '(não informado)'}")
    print(f"• Nota de foco:       {result.focus_note or '(não informada)'}")
    print(f"• Resolução:          {result.image_size[0]} × {result.image_size[1]} px")
    print(
        f"• Tabuleiro:          {result.chessboard_config.columns} × {result.chessboard_config.rows} cantos, "
        f"quadrado {result.chessboard_config.square_size_x * 1000:.2f} × {result.chessboard_config.square_size_y * 1000:.2f} mm"
    )
    print(
        f"• Imagens:            {total_input_images} encontradas | "
        f"{len(result.image_ids)} ajuste | {len(result.holdout_image_ids)} holdout | "
        f"{len(result.discarded_no_detection)} sem detecção | {len(result.discarded_duplicates)} duplicadas"
    )
    print(
        f"• Cobertura (treino): {result.coverage_pct:.1f}% "
        f"(grade {result.coverage_grid[0]}×{result.coverage_grid[1]})"
    )

    print("\n" + "-" * 84)
    print("MÉTRICAS DE REPROJEÇÃO")
    print("-" * 84)
    print(f"• RMS Ajuste (treino): {result.rms:.4f} px (n={len(result.image_ids)})")
    if result.holdout_rms is not None:
        print(
            f"• RMS Holdout (PnP):   {result.holdout_rms:.4f} px "
            f"(n={len(result.holdout_image_ids)}, seed={result.seed}, K/D fixos)"
        )
    else:
        print("• RMS Holdout (PnP):   N/A (holdout desabilitado ou poucas imagens)")

    print("\n" + "-" * 84)
    print("PARÂMETROS INTRÍNSECOS E CONDICIONAMENTO")
    print("-" * 84)
    print(f"• Distância focal:    fx = {fx:.2f} px | fy = {fy:.2f} px | fx/fy = {result.fx_fy_ratio:.5f}")
    print(
        f"• Ponto principal:    cx = {cx:.2f} px | cy = {cy:.2f} px "
        f"(deslocamento do centro: dx={dx:+.2f} px, dy={dy:+.2f} px, norma={result.principal_point_offset_norm_px:.2f} px)"
    )
    print(f"• Distorção D:        {np.array2string(result.D.ravel(), precision=5, suppress_small=False)}")
    if std_map:
        print("• Incertezas (stdDeviationsIntrinsics — 1 sigma):")
        print(
            f"    σ(fx)={std_map.get('fx', float('nan')):.3f} px | "
            f"σ(fy)={std_map.get('fy', float('nan')):.3f} px | "
            f"σ(cx)={std_map.get('cx', float('nan')):.3f} px | "
            f"σ(cy)={std_map.get('cy', float('nan')):.3f} px"
        )
        print(
            f"    σ(k1)={std_map.get('k1', float('nan')):.5f} | "
            f"σ(k2)={std_map.get('k2', float('nan')):.5f} | "
            f"σ(p1)={std_map.get('p1', float('nan')):.5f} | "
            f"σ(p2)={std_map.get('p2', float('nan')):.5f} | "
            f"σ(k3)={std_map.get('k3', float('nan')):.5f}"
        )

    if result.discarded_no_detection:
        print("\n• Imagens descartadas sem detecção:")
        for img_id in result.discarded_no_detection:
            print(f"    - {img_id}")

    if result.discarded_duplicates:
        print("\n• Poses quase duplicadas descartadas:")
        for item in result.discarded_duplicates:
            print(
                f"    - {item['image_id']} (semelhante a {item['similar_to']}, "
                f"dist={item['mean_dist_px']:.2f} px)"
            )

    worst_train = result.get_worst_views(top_k=5, split="train")
    if worst_train:
        print("\n• Piores imagens no ajuste (Top 5):")
        for item in worst_train:
            print(f"    - {item['image_id']:<36s} : {item['rms_px']:.4f} px")

    worst_holdout = result.get_worst_views(top_k=5, split="holdout")
    if worst_holdout:
        print("\n• Piores imagens no holdout (Top 5):")
        for item in worst_holdout:
            print(f"    - {item['image_id']:<36s} : {item['rms_px']:.4f} px")

    print("\n" + "-" * 84)
    print(f"• NPZ salvo em:       {npz_path}")
    print(f"• Relatório JSON em:  {json_path}")
    print("=" * 84)


def main() -> None:
    """Ponto de entrada do script de calibração intrínseca."""
    args = parse_arguments()
    images_dir = Path(args.images)
    if not images_dir.exists() or not images_dir.is_dir():
        logger.error("Diretório de imagens não encontrado: %s", images_dir)
        sys.exit(1)

    image_paths: List[Path] = sorted(p for p in images_dir.glob(args.glob) if p.is_file())
    if not image_paths:
        logger.error("Nenhuma imagem encontrada em %s com padrão %r.", images_dir, args.glob)
        sys.exit(1)

    meta = load_capture_metadata(images_dir)
    focus_note = args.focus_note or str(meta.get("focus_note", ""))
    device_desc = args.device_description or str(meta.get("device_description", ""))
    if not device_desc and meta.get("device"):
        device_desc = f"device={meta['device']}"

    sq_x = (args.square_mm_x if args.square_mm_x is not None else args.square_mm) / 1000.0
    sq_y = (args.square_mm_y if args.square_mm_y is not None else args.square_mm) / 1000.0
    cfg = ChessboardConfig(
        columns=args.cols,
        rows=args.rows,
        square_size_x=sq_x,
        square_size_y=sq_y,
    )

    try:
        result = calibrate_intrinsics(
            image_paths=image_paths,
            config=cfg,
            camera_id=args.camera,
            holdout_fraction=args.holdout,
            seed=args.seed,
            focus_note=focus_note,
            device_description=device_desc,
            similarity_threshold_px=args.similarity_threshold,
            coverage_grid=(args.grid_cols, args.grid_rows),
        )
    except Exception as exc:
        logger.error("Falha ao calibrar intrínsecos da câmera %s: %s", args.camera, exc)
        sys.exit(1)

    out_npz = (
        Path(args.out)
        if args.out
        else Path("data") / "calibration" / "intrinsics" / args.camera / f"intrinsics_{args.camera}.npz"
    )
    saved_npz = result.save(out_npz)

    report_path = (
        Path(args.report_json)
        if args.report_json
        else saved_npz.with_name(f"{saved_npz.stem}_report.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_payload = result.to_diagnostics_dict(top_k_worst=10)
    report_payload["input_directory"] = str(images_dir.resolve())
    report_payload["input_glob"] = args.glob
    report_payload["total_input_images"] = len(image_paths)
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary(result, len(image_paths), saved_npz, report_path.resolve())


if __name__ == "__main__":
    main()
