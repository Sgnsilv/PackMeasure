"""Exportação local estruturada de medições e artefatos visuais (Issue #7).

Salva em ``data/exports/<measurement_id>/``:
    - ``measurement_result.json`` com dimensões estimadas, qualidade, elegibilidade,
      recomendação (ou registro de confirmação do operador), metadados da sessão,
      parâmetros efetivos e tempos de processamento;
    - Imagens PNG disponíveis (par original, imagem anotada com OBB, retificadas,
      disparidade, profundidade, máscara/sobreposição de segmentação e projeção 2D
      no plano);
    - Pacote ``<measurement_id>.zip`` pronto para download pela interface.

Não exporta matrizes densas ou nuvens de pontos completas (`.npy` / `.ply`) para
evitar arquivos desnecessariamente grandes.
"""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import cv2
import numpy as np

from src.depth import render_depth_visualization
from src.disparity import render_disparity_visualization
from src.measurement import render_plane_projection_image
from src.packaging import PackageEvaluation, RecommendationResult
from src.segmentation import (
    render_segmentation_mask_image,
    render_segmentation_overlay,
)

if TYPE_CHECKING:
    from src.session import PipelineRunBundle

logger = logging.getLogger(__name__)

EXPORTS_DIR = Path("data/exports")


@dataclass
class ExportBundleResult:
    """Resumo dos arquivos exportados e do arquivo ZIP gerado."""

    measurement_id: str
    export_dir: Path
    json_path: Path
    zip_path: Path
    included_files: List[str]
    total_size_bytes: int
    zip_size_bytes: int
    created_at: str


def _json_sanitize(value: Any) -> Any:
    """Converte tipos NumPy e dataclasses simples para tipos nativos JSON."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_json_sanitize(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _json_sanitize(value.item())
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if hasattr(value, "value"):
        return _json_sanitize(value.value)
    return str(value)


def _save_png(dest_dir: Path, filename: str, img_bgr: Optional[np.ndarray], included: List[str]) -> None:
    """Salva uma imagem PNG se não nula e registra no índice de arquivos incluídos."""
    if img_bgr is None or img_bgr.size == 0:
        return
    path = dest_dir / filename
    ok = cv2.imwrite(str(path), img_bgr)
    if ok and path.exists():
        included.append(filename)


def _serialize_evaluation(ev: PackageEvaluation) -> Dict[str, Any]:
    return ev.to_dict()


def _serialize_recommendation(
    rec: Optional[RecommendationResult],
    released_after_operator_review: bool,
    operator_confirmation_dict: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if rec is None:
        return None
    best = rec.recommended
    return {
        "has_compatible": bool(rec.has_compatible),
        "released_after_operator_review": bool(released_after_operator_review),
        "operator_confirmation": operator_confirmation_dict,
        "recommended_package": (
            {
                "id": best.package.id,
                "name": best.package.name,
                "price_brl": float(best.package.price),
                "occupancy_ratio_pct": float(best.occupancy_ratio),
                "internal_volume_liters": float(best.internal_volume / 1000.0),
                "clearance_cm": {
                    "length": float(best.orientation.clearance_length),
                    "width": float(best.orientation.clearance_width),
                    "height": float(best.orientation.clearance_height),
                },
            }
            if best is not None
            else None
        ),
        "margin_per_face_cm": float(rec.margin_per_face),
        "wall_thickness_cm": float(rec.wall_thickness),
        "min_occupancy_threshold_pct": float(rec.min_occupancy_threshold),
        "evaluations": [_serialize_evaluation(ev) for ev in rec.evaluations],
    }


def build_measurement_export_payload(
    run: "PipelineRunBundle",
    included_files: List[str],
    exported_at: str,
) -> Dict[str, Any]:
    """Constrói o dicionário JSON estruturado para exportação da medição."""
    meas = run.measurement
    dimensions_block: Optional[Dict[str, Any]] = None
    quality_block: Dict[str, Any] = {}
    rec_block: Optional[Dict[str, Any]] = None

    if meas is not None:
        if meas.success and meas.bounding_box is not None:
            obb = meas.bounding_box
            dimensions_block = {
                "length_cm": float(obb.length_cm),
                "width_cm": float(obb.width_cm),
                "height_cm": float(obb.height_cm),
                "bounding_volume_liters": float(obb.bounding_volume_liters),
                "bounding_volume_cm3": float(obb.bounding_volume_cm3),
                "orientation_deg": float(obb.orientation_deg),
                "orientation_deg_mod90": float(obb.orientation_deg_mod90),
                "is_nearly_square": bool(obb.is_nearly_square),
                "center_3d_m": [float(v) for v in obb.center_3d_m],
                "base_center_3d_m": [float(v) for v in obb.base_center_3d_m],
                "coordinate_frame": obb.coordinate_frame,
                "is_estimated": True,
            }

        readiness = meas.recommendation_readiness
        qual = meas.quality
        quality_block = {
            "success": bool(meas.success),
            "status": meas.status,
            "quality_status": meas.quality_status.value,
            "physical_compatibility_status": meas.physical_compatibility_status,
            "dimensional_accuracy_validated": False,
            "eligibility": {
                "eligible": bool(meas.eligibility.eligible),
                "status": meas.eligibility.status,
                "blocking_codes": list(meas.eligibility.blocking_codes),
                "blocking_reasons": list(meas.eligibility.blocking_reasons),
                "advisory_warnings": list(meas.eligibility.advisory_warnings),
            },
            "recommendation_readiness": (
                {
                    "status": readiness.status.value,
                    "automatic_recommendation_allowed": bool(readiness.automatic_recommendation_allowed),
                    "requires_operator_review": bool(readiness.requires_operator_review),
                    "suggested_operator_action": readiness.suggested_operator_action,
                    "review_codes": list(readiness.review_codes),
                    "review_reasons": list(readiness.review_reasons),
                    "blocking_codes": list(readiness.blocking_codes),
                    "blocking_reasons": list(readiness.blocking_reasons),
                    "informational_warnings": list(readiness.informational_warnings),
                    "limitations_note": readiness.limitations_note,
                }
                if readiness is not None
                else None
            ),
            "dimensional_quality": {
                "points_used": int(qual.points_used),
                "raw_points_count": int(qual.raw_points_count),
                "object_depth_coverage_pct": qual.object_depth_coverage_pct,
                "point_density_per_cm2": qual.point_density_per_cm2,
                "occupied_octants_count": int(qual.occupied_octants_count),
                "base_gap_m": qual.base_gap_m,
                "below_plane_count": int(qual.below_plane_count),
                "below_plane_pct": float(qual.below_plane_pct),
                "review_codes": list(qual.review_codes),
                "review_reasons": list(qual.review_reasons),
                "failure_codes": list(qual.failure_codes),
            },
            "warnings": list(meas.warnings),
            "blocking_codes": list(meas.blocking_codes),
            "blocking_reasons": list(meas.blocking_reasons),
            "failure_reason": meas.failure_reason,
            "disclaimer": meas.disclaimer,
        }

        eff_rec = run.effective_recommendation
        if eff_rec is not None:
            op_conf_dict = (
                run.operator_confirmation.to_dict()
                if run.operator_confirmation is not None
                else None
            )
            rec_block = _serialize_recommendation(
                eff_rec,
                released_after_operator_review=run.recommendation_is_operator_confirmed,
                operator_confirmation_dict=op_conf_dict,
            )

    payload = {
        "schema_version": "1.0",
        "measurement_id": run.measurement_id,
        "capture_id": run.capture_id,
        "config_hash": run.config_hash,
        "created_at": run.created_at,
        "exported_at": exported_at,
        "source_kind": run.source_kind,
        "source_label": run.source_label,
        "is_offline_diagnostic": bool(run.is_offline_diagnostic),
        "is_synthetic": bool(run.is_synthetic),
        "dimensional_accuracy_validated": False,
        "error_message": run.error_message,
        "dimensions": dimensions_block,
        "quality": quality_block,
        "recommendation": rec_block,
        "session_metadata": run.session_snapshot,
        "parameters": run.params_snapshot,
        "timings_ms": dict(run.timings_ms),
        "included_files": list(included_files) + ["measurement_result.json"],
    }
    return _json_sanitize(payload)


def export_measurement_bundle(
    run: "PipelineRunBundle",
    export_root: Path = EXPORTS_DIR,
) -> ExportBundleResult:
    """Exporta os resultados e visualizações da medição para JSON, PNGs e arquivo ZIP."""
    root = Path(export_root)
    dest_dir = root / run.measurement_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    exported_at = datetime.now().astimezone().isoformat()
    included: List[str] = []

    # 1. Par estéreo original
    _save_png(dest_dir, "original_left.png", run.pair.left, included)
    _save_png(dest_dir, "original_right.png", run.pair.right, included)

    # 2. Esquerda anotada (original e retificada quando disponíveis)
    _save_png(dest_dir, "annotated_left_original.png", run.left_annotated_original_bgr, included)
    _save_png(dest_dir, "annotated_left_rectified.png", run.left_annotated_rectified_bgr, included)

    # 3. Retificação
    if run.rectification is not None:
        _save_png(dest_dir, "rectified_left.png", run.rectification.left_rectified, included)
        _save_png(dest_dir, "rectified_right.png", run.rectification.right_rectified, included)

    # 4. Disparidade e Profundidade
    if run.disparity is not None:
        try:
            disp_vis = render_disparity_visualization(
                run.disparity.disparity_px,
                run.disparity.valid_mask,
            )
            _save_png(dest_dir, "disparity_visualization.png", disp_vis, included)
        except Exception as exc:
            logger.warning("Não foi possível exportar imagem de disparidade: %s", exc)

    if run.depth is not None:
        try:
            depth_vis = render_depth_visualization(
                run.depth.depth_z_m,
                run.depth.valid_mask,
                min_depth_m=run.depth.config.min_depth_m,
                max_depth_m=run.depth.config.max_depth_m,
            )
            _save_png(dest_dir, "depth_visualization.png", depth_vis, included)
        except Exception as exc:
            logger.warning("Não foi possível exportar imagem de profundidade: %s", exc)

    # 5. Segmentação
    if run.reconstruction is not None:
        try:
            mask_vis = render_segmentation_mask_image(run.reconstruction.segmentation)
            _save_png(dest_dir, "segmentation_mask.png", mask_vis, included)
            if run.rectification is not None:
                ov_vis = render_segmentation_overlay(
                    run.rectification.left_rectified,
                    run.reconstruction.segmentation,
                )
                _save_png(dest_dir, "segmentation_overlay.png", ov_vis, included)
        except Exception as exc:
            logger.warning("Não foi possível exportar visualizações de segmentação: %s", exc)

    # 6. Projeção 2D no plano de apoio (quando OBB válida)
    if (
        run.measurement is not None
        and run.measurement.success
        and run.measurement.bounding_box is not None
        and run.reconstruction is not None
        and not run.reconstruction.object_cloud_filtered.is_empty
    ):
        try:
            proj_2d_img = render_plane_projection_image(
                cloud=run.reconstruction.object_cloud_filtered,
                obb=run.measurement.bounding_box,
            )
            _save_png(dest_dir, "plane_projection_2d.png", proj_2d_img, included)
        except Exception as exc:
            logger.warning("Não foi possível exportar projeção 2D da OBB no plano: %s", exc)

    # 7. JSON estruturado
    payload = build_measurement_export_payload(run, included_files=included, exported_at=exported_at)
    json_path = dest_dir / "measurement_result.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    included.append("measurement_result.json")

    # 8. Empacotamento ZIP
    zip_path = root / f"{run.measurement_id}.zip"
    total_bytes = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in included:
            fpath = dest_dir / fname
            if fpath.exists():
                total_bytes += int(fpath.stat().st_size)
                zf.write(fpath, arcname=f"{run.measurement_id}/{fname}")

    return ExportBundleResult(
        measurement_id=run.measurement_id,
        export_dir=dest_dir,
        json_path=json_path,
        zip_path=zip_path,
        included_files=included,
        total_size_bytes=total_bytes,
        zip_size_bytes=int(zip_path.stat().st_size) if zip_path.exists() else 0,
        created_at=exported_at,
    )
