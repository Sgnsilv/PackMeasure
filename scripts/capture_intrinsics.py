#!/usr/bin/env python3
"""Script de captura monocular guiada para calibração intrínseca (PackMeasure).

Permite coletar imagens individuais de uma câmera ('left' ou 'right') com:
- Leitura somente-consulta de controles de foco V4L2 via `v4l2-ctl --get-ctrl`
  (sem alterar nenhum controle automaticamente).
- Preview ao vivo com cantos detectados do tabuleiro de xadrez.
- Mapa de cobertura em grade sobreposto indicando células já cobertas pelas
  imagens salvas.
- Alerta visual e no terminal quando a pose atual é quase igual a uma já salva.
- Salvamento de PNG sem perdas permitido SOMENTE quando o tabuleiro é detectado.
- Registro persistente de `metadata.json` na pasta de saída.

Uso:
    python scripts/capture_intrinsics.py --device /dev/video0 --camera left \\
        --width 1280 --height 720 --fourcc MJPG --focus-note "autofoco off, focus_absolute=30"
    python scripts/capture_intrinsics.py --device /dev/video2 --camera right \\
        --width 1280 --height 720 --focus-note "Iriun foco travado no celular"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Adiciona o diretório raiz ao path para importar src
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import (
    ChessboardConfig,
    check_pose_similarity,
    compute_corner_coverage,
    compute_pose_distance_px,
    detect_corners,
)
from src.capture import CameraConfig, CameraDevice

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("capture_intrinsics")


def parse_arguments() -> argparse.Namespace:
    """Configura e analisa os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description=(
            "Captura monocular guiada de imagens de tabuleiro de xadrez para "
            "calibração intrínseca independente por câmera (PackMeasure)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    group_cam = parser.add_argument_group("Dispositivo e Câmera")
    group_cam.add_argument(
        "--device",
        type=str,
        required=True,
        help="Caminho V4L2 (/dev/videoX) ou índice numérico da câmera (ex: 0, 2, /dev/video0).",
    )
    group_cam.add_argument(
        "--camera",
        type=str,
        required=True,
        choices=["left", "right"],
        help="Identificador lógico da câmera a ser calibrada ('left' ou 'right').",
    )
    group_cam.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Largura desejada do frame em pixels.",
    )
    group_cam.add_argument(
        "--height",
        type=int,
        default=720,
        help="Altura desejada do frame em pixels.",
    )
    group_cam.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Taxa de quadros desejada (FPS).",
    )
    group_cam.add_argument(
        "--fourcc",
        type=str,
        default=None,
        help="Codec FourCC opcional (ex: MJPG, YUYV). Omitir mantém o padrão do driver.",
    )
    group_cam.add_argument(
        "--device-description",
        type=str,
        default="",
        help="Descrição livre do dispositivo (ex: 'Webcam USB Logitech' ou 'Celular via Iriun').",
    )
    group_cam.add_argument(
        "--focus-note",
        type=str,
        default="",
        help="Nota livre sobre o foco (ex: 'webcam focus_absolute=30, autofoco off').",
    )

    group_out = parser.add_argument_group("Saída e Tabuleiro")
    group_out.add_argument(
        "--out",
        type=str,
        default=None,
        help=(
            "Diretório de saída para os PNGs e metadata.json. "
            "Se omitido, usa data/calibration/intrinsics/<camera>/images."
        ),
    )
    group_out.add_argument(
        "--cols",
        type=int,
        default=9,
        help="Quantidade de cantos internos horizontais do tabuleiro.",
    )
    group_out.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Quantidade de cantos internos verticais do tabuleiro.",
    )

    group_guide = parser.add_argument_group("Guia Visual e Diversidade")
    group_guide.add_argument(
        "--similarity-threshold",
        type=float,
        default=20.0,
        help="Limiar em pixels (distância média entre cantos) para avisar sobre pose quase repetida.",
    )
    group_guide.add_argument(
        "--grid-cols",
        type=int,
        default=8,
        help="Número de colunas da grade de cobertura sobreposta ao preview.",
    )
    group_guide.add_argument(
        "--grid-rows",
        type=int,
        default=6,
        help="Número de linhas da grade de cobertura sobreposta ao preview.",
    )

    return parser.parse_args()


def resolve_v4l2_device_path(device: str) -> Optional[str]:
    """Resolve caminho /dev/videoX quando a fonte corresponde a dispositivo V4L2 local."""
    dev_str = str(device).strip()
    candidate: Optional[str] = None
    if dev_str.isdigit():
        candidate = f"/dev/video{dev_str}"
    elif dev_str.startswith("/dev/video"):
        candidate = dev_str
    else:
        return None

    try:
        st = os.stat(candidate)
        if stat.S_ISCHR(st.st_mode):
            return candidate
    except OSError:
        return None
    return None


def inspect_v4l2_focus_controls(device: str) -> Dict[str, Any]:
    """Consulta controles de foco V4L2 via v4l2-ctl --get-ctrl sem alterar configurações.

    Nunca invoca --set-ctrl. Se o dispositivo não for V4L2 real, se v4l2-ctl não
    estiver disponível ou se o driver não expuser controles de foco (ex: Iriun),
    emite apenas um aviso e retorna o diagnóstico coletado.
    """
    info: Dict[str, Any] = {
        "v4l2_device": None,
        "status": "not_v4l2",
        "controls": {},
        "warnings": [],
    }

    dev_path = resolve_v4l2_device_path(device)
    if dev_path is None:
        msg = f"Dispositivo {device!r} não é um dispositivo de caractere V4L2 local; pulando leitura de foco."
        logger.warning(msg)
        info["warnings"].append(msg)
        return info

    info["v4l2_device"] = dev_path
    ctrl_names = ["focus_automatic_continuous", "focus_absolute"]
    any_ok = False

    for ctrl in ctrl_names:
        cmd = ["v4l2-ctl", "-d", dev_path, f"--get-ctrl={ctrl}"]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except FileNotFoundError:
            msg = "Utilitário 'v4l2-ctl' não encontrado no PATH; não foi possível ler controles de foco."
            logger.warning(msg)
            info["status"] = "v4l2_ctl_missing"
            info["warnings"].append(msg)
            return info
        except Exception as exc:
            msg = f"Falha ao consultar controle V4L2 '{ctrl}' em {dev_path}: {exc}"
            logger.warning(msg)
            info["warnings"].append(msg)
            continue

        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            if ":" in line:
                key, val = line.split(":", 1)
                info["controls"][key.strip()] = val.strip()
            else:
                info["controls"][ctrl] = line
            any_ok = True
        else:
            err_txt = (proc.stderr or proc.stdout or "controle indisponível").strip()
            info["warnings"].append(f"{ctrl}: {err_txt}")

    if any_ok:
        info["status"] = "ok"
        print(f"[V4L2] Controles de foco lidos em {dev_path} (somente leitura):")
        for k, v in info["controls"].items():
            print(f"       - {k}: {v}")
        for w in info["warnings"]:
            print(f"       [AVISO] {w}")
    else:
        info["status"] = "unavailable"
        print(
            f"[AVISO V4L2] Não foi possível ler controles de foco em {dev_path} "
            "(comum em câmeras virtuais como Iriun/v4l2loopback ou webcams de foco fixo)."
        )
        for w in info["warnings"]:
            print(f"             Detalhe: {w}")

    return info


def scan_existing_captures(
    out_dir: Path,
    cfg: ChessboardConfig,
) -> Tuple[List[str], List[np.ndarray]]:
    """Carrega detecções de PNGs já presentes no diretório para retomar contagem e cobertura."""
    existing_ids: List[str] = []
    existing_corners: List[np.ndarray] = []
    png_files = sorted(out_dir.glob("*.png"))
    if not png_files:
        return existing_ids, existing_corners

    logger.info("Encontradas %d imagens PNG existentes em %s. Indexando cobertura...", len(png_files), out_dir)
    for p in png_files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        det = detect_corners(img, config=cfg, prefer_sb=True, annotate=False)
        if det.found and det.corners is not None:
            existing_ids.append(p.stem)
            existing_corners.append(det.corners)
    return existing_ids, existing_corners


def draw_coverage_and_hud(
    frame: np.ndarray,
    cfg: ChessboardConfig,
    found: bool,
    corners: Optional[np.ndarray],
    cell_counts: np.ndarray,
    coverage_pct: float,
    saved_count: int,
    camera_id: str,
    similar_warning: Optional[str],
    status_flash: Optional[str],
) -> np.ndarray:
    """Desenha grade de cobertura, cantos detectados e painel HUD sobre cópia do frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    grid_rows, grid_cols = cell_counts.shape

    # Sobreposição translúcida da grade de cobertura
    overlay = vis.copy()
    cell_w = w / float(grid_cols)
    cell_h = h / float(grid_rows)
    for r in range(grid_rows):
        y0 = int(round(r * cell_h))
        y1 = int(round((r + 1) * cell_h))
        for c in range(grid_cols):
            x0 = int(round(c * cell_w))
            x1 = int(round((c + 1) * cell_w))
            if cell_counts[r, c] > 0:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (40, 180, 60), -1)
    cv2.addWeighted(overlay, 0.22, vis, 0.78, 0.0, vis)

    # Linhas da grade
    for c in range(1, grid_cols):
        x = int(round(c * cell_w))
        cv2.line(vis, (x, 0), (x, h), (180, 180, 180), 1)
    for r in range(1, grid_rows):
        y = int(round(r * cell_h))
        cv2.line(vis, (0, y), (w, y), (180, 180, 180), 1)

    # Cantos do tabuleiro
    if found and corners is not None:
        cv2.drawChessboardCorners(vis, cfg.pattern_size, corners, True)

    # Faixa superior de status
    cv2.rectangle(vis, (0, 0), (w, 84), (20, 20, 20), -1)
    det_color = (80, 230, 80) if found else (70, 70, 235)
    det_label = "TABULEIRO DETECTADO" if found else "SEM DETECCAO"
    cv2.putText(
        vis,
        f"Camera: {camera_id.upper()} | Resolucao: {w}x{h} | Salvas: {saved_count} | Cobertura: {coverage_pct:.1f}%",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Status: {det_label}   |   [ESPACO/S]: Salvar (so com deteccao)   [Q/ESC]: Sair",
        (14, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        det_color,
        2,
        cv2.LINE_AA,
    )

    if similar_warning:
        cv2.rectangle(vis, (0, 84), (w, 120), (0, 140, 230), -1)
        cv2.putText(
            vis,
            similar_warning,
            (14, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    if status_flash:
        cv2.rectangle(vis, (0, h - 42), (w, h), (35, 110, 45), -1)
        cv2.putText(
            vis,
            status_flash,
            (14, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return vis


def write_metadata(
    out_dir: Path,
    args: argparse.Namespace,
    device: CameraDevice,
    v4l2_info: Dict[str, Any],
    started_at: str,
    saved_ids: List[str],
    coverage_pct: float,
) -> Path:
    """Grava metadata.json com informações da sessão de captura."""
    meta_path = out_dir / "metadata.json"
    eff_res = device.effective_resolution
    payload = {
        "camera_id": args.camera,
        "device": args.device,
        "device_description": args.device_description,
        "requested_resolution": [int(args.width), int(args.height)],
        "effective_resolution": [int(eff_res[0]), int(eff_res[1])] if eff_res else None,
        "requested_fps": int(args.fps),
        "effective_fps": float(device.effective_fps) if device.effective_fps is not None else None,
        "requested_fourcc": args.fourcc,
        "effective_fourcc": device.effective_fourcc,
        "focus_note": args.focus_note,
        "v4l2_focus_controls": v4l2_info,
        "chessboard": {
            "columns": int(args.cols),
            "rows": int(args.rows),
        },
        "coverage_grid": [int(args.grid_cols), int(args.grid_rows)],
        "coverage_pct": round(float(coverage_pct), 2),
        "similarity_threshold_px": float(args.similarity_threshold),
        "started_at": started_at,
        "updated_at": datetime.now().astimezone().isoformat(),
        "num_images": len(saved_ids),
        "images": [f"{img_id}.png" for img_id in saved_ids],
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_path


def main() -> None:
    """Ponto de entrada do script de captura monocular."""
    args = parse_arguments()

    out_dir = (
        Path(args.out)
        if args.out
        else Path("data") / "calibration" / "intrinsics" / args.camera / "images"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ChessboardConfig(columns=args.cols, rows=args.rows)
    started_at = datetime.now().astimezone().isoformat()

    print("=" * 80)
    print(f"PACKMEASURE — CAPTURA MONOCULAR DE INTRÍNSECOS ({args.camera.upper()})")
    print("=" * 80)
    print(f"• Dispositivo: {args.device}")
    print(f"• Resolução:   {args.width} × {args.height} @ {args.fps} FPS | FourCC: {args.fourcc or 'padrão'}")
    print(f"• Tabuleiro:   {cfg.columns} × {cfg.rows} cantos internos")
    print(f"• Saída:       {out_dir.resolve()}")
    if args.focus_note:
        print(f"• Nota foco:   {args.focus_note}")

    # 1. Consulta somente-leitura dos controles de foco V4L2
    v4l2_info = inspect_v4l2_focus_controls(args.device)

    # 2. Indexa capturas já existentes no diretório (se houver)
    saved_ids, saved_corners = scan_existing_captures(out_dir, cfg)
    if saved_ids:
        print(f"• Sessão retomada com {len(saved_ids)} imagens válidas já salvas em {out_dir}.")

    cam_cfg = CameraConfig(
        source=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fourcc=args.fourcc,
    )
    cam = CameraDevice(cam_cfg, name=f"Intrínsecos ({args.camera})")

    window_name = f"PackMeasure - Captura Intrinsecos ({args.camera})"
    status_flash: Optional[str] = None
    flash_frames = 0

    try:
        cam.open()
        eff_res = cam.effective_resolution or (args.width, args.height)
        coverage_pct, cell_counts = compute_corner_coverage(
            saved_corners,
            image_size=eff_res,
            grid_cols=args.grid_cols,
            grid_rows=args.grid_rows,
        )
        write_metadata(out_dir, args, cam, v4l2_info, started_at, saved_ids, coverage_pct)

        print("\nControles na janela de preview:")
        print("  - ESPAÇO ou S : salvar imagem PNG sem perdas (somente com tabuleiro detectado)")
        print("  - Q ou ESC    : encerrar captura e atualizar metadata.json\n")

        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                logger.warning("Falha ao ler frame da câmera; tentando novamente...")
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                continue

            cur_size = (int(frame.shape[1]), int(frame.shape[0]))
            det = detect_corners(frame, config=cfg, prefer_sb=True, annotate=False)

            similar_warning: Optional[str] = None
            sim_idx: Optional[int] = None
            sim_dist: Optional[float] = None
            if det.found and det.corners is not None and saved_corners:
                sim_idx = check_pose_similarity(
                    det.corners,
                    saved_corners,
                    threshold_px=args.similarity_threshold,
                    allow_reversed=True,
                )
                if sim_idx is not None:
                    sim_dist = compute_pose_distance_px(det.corners, saved_corners[sim_idx], allow_reversed=True)
                    similar_warning = (
                        f"AVISO: Pose muito semelhante a #{sim_idx + 1} ({saved_ids[sim_idx]}, "
                        f"dist={sim_dist:.1f} px < {args.similarity_threshold:.1f} px)"
                    )

            coverage_pct, cell_counts = compute_corner_coverage(
                saved_corners,
                image_size=cur_size,
                grid_cols=args.grid_cols,
                grid_rows=args.grid_rows,
            )

            vis = draw_coverage_and_hud(
                frame=frame,
                cfg=cfg,
                found=det.found,
                corners=det.corners,
                cell_counts=cell_counts,
                coverage_pct=coverage_pct,
                saved_count=len(saved_ids),
                camera_id=args.camera,
                similar_warning=similar_warning,
                status_flash=status_flash if flash_frames > 0 else None,
            )
            if flash_frames > 0:
                flash_frames -= 1

            cv2.imshow(window_name, vis)
            key = cv2.waitKey(15) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (32, ord("s"), ord("S")):
                if not det.found or det.corners is None:
                    print("[IGNORADO] Tabuleiro não detectado no frame atual — nada foi salvo.")
                    status_flash = "Tabuleiro nao detectado: captura ignorada."
                    flash_frames = 25
                    continue

                if sim_idx is not None and sim_dist is not None:
                    print(
                        f"[AVISO] Pose muito próxima da captura #{sim_idx + 1} ({saved_ids[sim_idx]}, "
                        f"dist={sim_dist:.1f} px). Considere variar posição/inclinação."
                    )

                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                img_id = f"intr_{args.camera}_{ts}"
                img_path = out_dir / f"{img_id}.png"
                # PNG é sempre sem perdas; nível 3 equilibra velocidade e tamanho sem perda alguma
                saved_ok = cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not saved_ok:
                    logger.error("Falha ao salvar imagem em %s", img_path)
                    status_flash = "ERRO ao gravar imagem PNG!"
                    flash_frames = 30
                    continue

                saved_ids.append(img_id)
                saved_corners.append(det.corners.copy())
                coverage_pct, cell_counts = compute_corner_coverage(
                    saved_corners,
                    image_size=cur_size,
                    grid_cols=args.grid_cols,
                    grid_rows=args.grid_rows,
                )
                write_metadata(out_dir, args, cam, v4l2_info, started_at, saved_ids, coverage_pct)
                print(
                    f"[SALVO #{len(saved_ids):02d}] {img_path.name} | "
                    f"Cobertura: {coverage_pct:.1f}% ({int(np.count_nonzero(cell_counts > 0))}/{cell_counts.size} células)"
                )
                status_flash = f"Salvo #{len(saved_ids):02d}: {img_path.name} (cobertura {coverage_pct:.1f}%)"
                flash_frames = 30

    except KeyboardInterrupt:
        print("\nCaptura interrompida pelo usuário.")
    finally:
        eff_res = cam.effective_resolution or (args.width, args.height)
        coverage_pct, _ = compute_corner_coverage(
            saved_corners,
            image_size=eff_res,
            grid_cols=args.grid_cols,
            grid_rows=args.grid_rows,
        )
        meta_path = write_metadata(out_dir, args, cam, v4l2_info, started_at, saved_ids, coverage_pct)
        cam.release()
        cv2.destroyAllWindows()
        print("\n" + "=" * 80)
        print(f"Sessão encerrada: {len(saved_ids)} imagens válidas | Cobertura: {coverage_pct:.1f}%")
        print(f"Metadados salvos em: {meta_path.resolve()}")
        print("=" * 80)


if __name__ == "__main__":
    main()
