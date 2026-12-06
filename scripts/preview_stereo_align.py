#!/usr/bin/env python3
"""Preview lado a lado das duas câmeras com grade e mira central (PackMeasure).

Auxilia no alinhamento físico do par estéreo antes da captura definitiva:
- Exibe as duas câmeras lado a lado com grade regular e mira no centro (w/2, h/2).
- Traça linhas horizontais contínuas atravessando os dois quadros para conferir
  nivelamento vertical (altura/pitch/roll) entre as câmeras.
- Opcionalmente exibe a marca do ponto principal (cx, cy) dos intrínsecos salvos.
- Tecla [C] alterna detecção do tabuleiro para medir o deslocamento (du, dv) em
  pixels do centro do tabuleiro entre esquerda e direita em tempo real.

Uso:
    .venv/bin/python scripts/preview_stereo_align.py \\
        --left-device /dev/video0 --right-device /dev/video1 --right-fourcc MJPG
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import (
    ChessboardConfig,
    IntrinsicsCalibration,
    check_pose_similarity,
    detect_stereo_corners,
    list_saved_calibration_pairs,
    save_calibration_pair_to_disk,
)
from src.capture import CameraConfig, StereoCameraCapture

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("preview_stereo_align")


def parse_arguments() -> argparse.Namespace:
    """Configura e analisa os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Preview lado a lado com grade, linhas horizontais e mira central para alinhar o par estéreo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--left-device", type=str, default="/dev/video0", help="Dispositivo da câmera esquerda.")
    parser.add_argument("--right-device", type=str, default="/dev/video1", help="Dispositivo da câmera direita.")
    parser.add_argument("--left-fourcc", type=str, default=None, help="FourCC opcional da câmera esquerda (ex: MJPG).")
    parser.add_argument("--right-fourcc", type=str, default="MJPG", help="FourCC opcional da câmera direita (ex: MJPG).")
    parser.add_argument("--width", type=int, default=1280, help="Largura do frame em pixels.")
    parser.add_argument("--height", type=int, default=720, help="Altura do frame em pixels.")
    parser.add_argument("--fps", type=int, default=30, help="FPS desejado.")
    parser.add_argument("--grid-cols", type=int, default=8, help="Número de colunas da grade por imagem.")
    parser.add_argument("--grid-rows", type=int, default=6, help="Número de linhas da grade por imagem.")
    parser.add_argument("--scale", type=float, default=0.55, help="Fator de escala da janela combinada lado a lado.")
    parser.add_argument("--cols", type=int, default=9, help="Cantos internos horizontais do tabuleiro (modo [C]).")
    parser.add_argument("--rows", type=int, default=6, help="Cantos internos verticais do tabuleiro (modo [C]).")
    parser.add_argument(
        "--left-intrinsics",
        type=str,
        default=None,
        help="NPZ opcional de intrínsecos da câmera esquerda (marca o ponto principal cx, cy).",
    )
    parser.add_argument(
        "--right-intrinsics",
        type=str,
        default=None,
        help="NPZ opcional de intrínsecos da câmera direita (marca o ponto principal cx, cy).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/calibration/pairs",
        help="Diretório para salvar pares estéreo ao pressionar ESPAÇO/S (somente com tabuleiro válido em ambas).",
    )
    return parser.parse_args()


def draw_panel_overlay(
    frame: np.ndarray,
    label: str,
    grid_cols: int,
    grid_rows: int,
    show_grid: bool,
    pp_xy: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Desenha grade, mira central e ponto principal opcional sobre uma imagem."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    if show_grid:
        for c in range(1, grid_cols):
            x = int(round(c * w / float(grid_cols)))
            color = (0, 220, 220) if c * 2 == grid_cols else (160, 160, 160)
            thick = 2 if c * 2 == grid_cols else 1
            cv2.line(vis, (x, 0), (x, h), color, thick)
        for r in range(1, grid_rows):
            y = int(round(r * h / float(grid_rows)))
            color = (0, 220, 220) if r * 2 == grid_rows else (160, 160, 160)
            thick = 2 if r * 2 == grid_rows else 1
            cv2.line(vis, (0, y), (w, y), color, thick)

    # Mira no centro geométrico da imagem (w/2, h/2)
    cx, cy = w // 2, h // 2
    cv2.drawMarker(vis, (cx, cy), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=34, thickness=2)
    cv2.circle(vis, (cx, cy), 14, (0, 255, 0), 2)
    cv2.putText(
        vis,
        f"Centro ({cx},{cy})",
        (cx + 18, cy - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Ponto principal intrínseco opcional (cx_k, cy_k)
    if pp_xy is not None:
        px, py = int(round(pp_xy[0])), int(round(pp_xy[1]))
        cv2.drawMarker(vis, (px, py), (0, 165, 255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=22, thickness=2)
        cv2.putText(
            vis,
            f"PP ({px},{py})",
            (px + 12, py + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    # Rótulo no topo
    cv2.rectangle(vis, (0, 0), (w, 40), (20, 20, 20), -1)
    cv2.putText(vis, label, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
    return vis


def main() -> None:
    """Loop interativo de alinhamento estéreo."""
    args = parse_arguments()

    left_pp: Optional[Tuple[float, float]] = None
    right_pp: Optional[Tuple[float, float]] = None
    if args.left_intrinsics and Path(args.left_intrinsics).exists():
        li = IntrinsicsCalibration.load(args.left_intrinsics)
        left_pp = (float(li.K[0, 2]), float(li.K[1, 2]))
    if args.right_intrinsics and Path(args.right_intrinsics).exists():
        ri = IntrinsicsCalibration.load(args.right_intrinsics)
        right_pp = (float(ri.K[0, 2]), float(ri.K[1, 2]))

    left_cfg = CameraConfig(source=args.left_device, width=args.width, height=args.height, fps=args.fps, fourcc=args.left_fourcc)
    right_cfg = CameraConfig(source=args.right_device, width=args.width, height=args.height, fps=args.fps, fourcc=args.right_fourcc)
    stereo = StereoCameraCapture(left_config=left_cfg, right_config=right_cfg)
    board_cfg = ChessboardConfig(columns=args.cols, rows=args.rows)

    show_grid = True
    show_hlines = True
    detect_board = False
    out_dir = Path(args.out)
    saved_count = len(list_saved_calibration_pairs(out_dir))
    flash_msg = ""
    flash_frames = 0
    window_name = "PackMeasure - Alinhamento Estereo (Esquerda | Direita)"

    print("=" * 78)
    print("PACKMEASURE — PREVIEW DE ALINHAMENTO E CAPTURA ESTÉREO")
    print("=" * 78)
    print(f"• Esquerda: {args.left_device} (FourCC={args.left_fourcc or 'padrão'})")
    print(f"• Direita:  {args.right_device} (FourCC={args.right_fourcc or 'padrão'})")
    print(f"• Pasta de pares: {out_dir.resolve()} (já salvos: {saved_count})")
    print("Controles:")
    print("  [G] Ligar/desligar grade")
    print("  [H] Ligar/desligar linhas horizontais contínuas entre os 2 quadros")
    print("  [C] Ligar/desligar detecção do tabuleiro (mostra Δu, Δv entre as câmeras)")
    print("  [ESPAÇO/S] Salvar par estéreo sincronizado (só se o tabuleiro for detectado nas duas)")
    print("  [Q/ESC] Sair (feche antes de abrir as câmeras no Streamlit)")
    print("=" * 78)

    try:
        stereo.open()
        while True:
            try:
                pair = stereo.read(flush_buffer=False)
            except Exception as exc:
                logger.warning("Falha temporária na leitura estéreo: %s", exc)
                if (cv2.waitKey(30) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break
                continue

            vis_l = draw_panel_overlay(
                pair.left,
                f"ESQUERDA ({args.left_device}) {pair.left.shape[1]}x{pair.left.shape[0]}",
                args.grid_cols,
                args.grid_rows,
                show_grid,
                pp_xy=left_pp,
            )
            vis_r = draw_panel_overlay(
                pair.right,
                f"DIREITA ({args.right_device}) {pair.right.shape[1]}x{pair.right.shape[0]}",
                args.grid_cols,
                args.grid_rows,
                show_grid,
                pp_xy=right_pp,
            )

            footer_txt = (
                f"Pares salvos: {saved_count} | [G] Grade | [H] Horiz | [C] Tabuleiro | "
                f"[ESPACO/S] Salvar par | [Q/ESC] Sair"
            )
            last_sres = None
            if detect_board:
                last_sres = detect_stereo_corners(pair.left, pair.right, config=board_cfg, prefer_sb=True, annotate=False)
                if last_sres.is_valid and last_sres.left.corners is not None and last_sres.right.corners is not None:
                    cv2.drawChessboardCorners(vis_l, board_cfg.pattern_size, last_sres.left.corners, True)
                    cv2.drawChessboardCorners(vis_r, board_cfg.pattern_size, last_sres.right.corners, True)
                    c_l = last_sres.left.corners.reshape(-1, 2).mean(axis=0)
                    c_r = last_sres.right.corners.reshape(-1, 2).mean(axis=0)
                    du = float(c_l[0] - c_r[0])
                    dv = float(c_l[1] - c_r[1])
                    cv2.circle(vis_l, (int(c_l[0]), int(c_l[1])), 8, (255, 0, 255), -1)
                    cv2.circle(vis_r, (int(c_r[0]), int(c_r[1])), 8, (255, 0, 255), -1)
                    footer_txt = (
                        f"Pares: {saved_count} | TABULEIRO OK | du={du:+.1f} px | dv={dv:+.1f} px | [ESPACO/S] Salvar"
                    )
                else:
                    footer_txt = f"Pares: {saved_count} | TABULEIRO: {last_sres.rejection_reason or 'aguardando deteccao'}"

            if flash_frames > 0:
                footer_txt = flash_msg
                flash_frames -= 1

            # Junta lado a lado com divisória central
            h_full, w_full = vis_l.shape[:2]
            combined = np.hstack([vis_l, vis_r])
            cv2.line(combined, (w_full, 0), (w_full, h_full), (0, 255, 255), 3)

            # Linhas horizontais contínuas para checar nivelamento vertical
            if show_hlines:
                for frac in (0.25, 0.50, 0.75):
                    y = int(round(h_full * frac))
                    col = (0, 255, 255) if frac == 0.50 else (255, 180, 0)
                    cv2.line(combined, (0, y), (w_full * 2, y), col, 1)

            # Redimensiona para caber bem na tela
            scale = max(0.25, min(1.0, float(args.scale)))
            disp = cv2.resize(
                combined,
                (int(round(combined.shape[1] * scale)), int(round(combined.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )

            # Faixa de rodapé
            bar = np.zeros((34, disp.shape[1], 3), dtype=np.uint8)
            bar[:] = (22, 22, 22)
            cv2.putText(bar, footer_txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            disp = np.vstack([disp, bar])

            cv2.imshow(window_name, disp)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("g"), ord("G")):
                show_grid = not show_grid
            elif key in (ord("h"), ord("H")):
                show_hlines = not show_hlines
            elif key in (ord("c"), ord("C")):
                detect_board = not detect_board
            elif key in (32, ord("s"), ord("S")):
                check_res = (
                    last_sres
                    if last_sres is not None
                    else detect_stereo_corners(pair.left, pair.right, config=board_cfg, prefer_sb=True, annotate=False)
                )
                if check_res.is_valid:
                    _, _, pid = save_calibration_pair_to_disk(pair, directory=out_dir)
                    saved_count += 1
                    print(f"[PAR SALVO #{saved_count:02d}] {pid}")
                    flash_msg = f"SALVO #{saved_count:02d}: {pid}"
                    flash_frames = 25
                else:
                    reason = check_res.rejection_reason or "tabuleiro nao detectado nas duas cameras"
                    print(f"[IGNORADO] {reason}")
                    flash_msg = f"NAO SALVO: {reason}"
                    flash_frames = 25
    except KeyboardInterrupt:
        pass
    finally:
        stereo.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
