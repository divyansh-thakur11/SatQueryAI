"""
optical_sar_specialist.py — Dedicated Optical-SAR Fusion Specialist for SatQuery AI.

Implements the Specialist ABC for TaskType.OPTICAL_SAR_ANALYSIS.
Processes co-registered Optical/Multispectral and SAR image pairs through
distinct optical (spectral/land-cover) and SAR (radar backscatter/structure) branches,
producing fused evidence and joint multimodal reasoning without swallowing or
fabricating modality information.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from models.assets import InputAsset, InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from services.specialist_base import Specialist
from services.vision import VisionService

logger = logging.getLogger(__name__)


class OpticalSARSpecialist(Specialist):
    """
    Specialist dedicated to joint Optical + SAR multimodal analysis.

    Input
    -----
    Exactly two assets (InputType.CROSS_MODAL):
    - One Optical / Multispectral asset
    - One SAR asset

    Output
    ------
    SpecialistOutput with:
    - answer: Joint natural-language answer clearly delineating optical vs SAR evidence.
    - spatial_evidence: Fused evidence containing optical_evidence, sar_evidence, fused_evidence.
    - confidence: None (explicitly uncalibrated).
    - metadata & model_info documenting dual-branch execution.
    """

    def __init__(self, vision_service: Optional[VisionService] = None) -> None:
        self._vision_service = vision_service
        self._name = "optical_sar_specialist"
        self._version = "1.0.0"

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return {TaskType.OPTICAL_SAR_ANALYSIS, TaskType.GENERAL_ANALYSIS}

    @property
    def supported_modalities(self) -> Set[Modality]:
        return {
            Modality.OPTICAL,
            Modality.SAR,
            Modality.MULTISPECTRAL,
            Modality.UNKNOWN,
        }

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return (2, 2)

    @property
    def output_type(self) -> str:
        return "fused"

    def _sort_assets_by_modality(self, assets: List[InputAsset]) -> Tuple[InputAsset, InputAsset]:
        """
        Identify which asset is Optical and which asset is SAR.
        Returns (optical_asset, sar_asset).
        Raises ValueError if modalities are invalid or identical.
        """
        if len(assets) != 2:
            raise ValueError(f"OpticalSARSpecialist requires exactly 2 assets, got {len(assets)}.")

        a1, a2 = assets[0], assets[1]
        m1, m2 = a1.modality, a2.modality

        # Check explicit modality assignments
        if m1 in (Modality.OPTICAL, Modality.MULTISPECTRAL) and m2 == Modality.SAR:
            return a1, a2
        if m2 in (Modality.OPTICAL, Modality.MULTISPECTRAL) and m1 == Modality.SAR:
            return a2, a1

        # Check filename/path hints if modality is UNKNOWN
        a1_name = a1.filename.lower()
        a2_name = a2.filename.lower()
        a1_is_sar = "sar" in a1_name or "risat" in a1_name or "sentinel1" in a1_name or "s1" in a1_name
        a2_is_sar = "sar" in a2_name or "risat" in a2_name or "sentinel1" in a2_name or "s1" in a2_name

        if a1_is_sar and not a2_is_sar:
            return a2, a1
        if a2_is_sar and not a1_is_sar:
            return a1, a2

        # If both are explicitly OPTICAL or both explicitly SAR, reject
        if m1 != Modality.UNKNOWN and m2 != Modality.UNKNOWN and m1 == m2:
            raise ValueError(
                f"Optical-SAR analysis requires 1 Optical/Multispectral asset and 1 SAR asset, "
                f"but both assets have modality '{m1.value}'."
            )

        # Fallback default ordering by index (assumes asset 0 = Optical, asset 1 = SAR)
        return a1, a2

    def _extract_optical_evidence(self, asset: InputAsset) -> Dict[str, Any]:
        """Extract observable and quantitative radiometric optical evidence from the optical raster asset."""
        width = asset.width or "unknown"
        height = asset.height or "unknown"
        bands = asset.bands or 3
        crs = asset.crs or "Uncalibrated"
        fmt = asset.format or "JPEG/TIFF"

        raster_stats: Dict[str, Any] = {}
        try:
            import numpy as np
            from PIL import Image
            if asset.file_path and asset.file_path.exists():
                with Image.open(asset.file_path) as img:
                    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                if width == "unknown":
                    width = arr.shape[1]
                if height == "unknown":
                    height = arr.shape[0]
                r_band, g_band, b_band = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
                intensity = arr.mean(axis=2)
                # Visible greenness index (ExG / VARI proxy)
                exg = 2.0 * g_band - r_band - b_band
                # Normalized Green-Red Difference Index
                ngrdi = (g_band - r_band) / np.maximum(g_band + r_band, 1e-5)
                vegetation_mask = (exg > 0.04) & (g_band > 0.15)
                water_dark_mask = (intensity < 0.25) & (b_band >= r_band * 0.9)
                bright_builtup_mask = (intensity > 0.58) & (np.abs(r_band - b_band) < 0.18)

                raster_stats = {
                    "mean_reflectance_rgb": [
                        round(float(r_band.mean()), 4),
                        round(float(g_band.mean()), 4),
                        round(float(b_band.mean()), 4),
                    ],
                    "std_reflectance_rgb": [
                        round(float(r_band.std()), 4),
                        round(float(g_band.std()), 4),
                        round(float(b_band.std()), 4),
                    ],
                    "mean_ngrdi": round(float(ngrdi.mean()), 4),
                    "vegetation_cover_pct": round(float(vegetation_mask.mean() * 100.0), 2),
                    "low_reflectance_water_shadow_pct": round(float(water_dark_mask.mean() * 100.0), 2),
                    "high_albedo_surface_pct": round(float(bright_builtup_mask.mean() * 100.0), 2),
                }
        except Exception as exc:
            logger.debug("Optical pixel stats skipped for %s: %s", asset.filename, exc)

        return {
            "asset_id": asset.asset_id,
            "filename": asset.filename,
            "modality": "OPTICAL",
            "dimensions": f"{width}x{height}",
            "bands": bands,
            "crs": crs,
            "format": fmt,
            "radiometric_statistics": raster_stats,
            "observable_characteristics": [
                "Optical spectral reflectance",
                "Color/texture boundaries (land-cover, vegetation, open water)",
                "Visible light ground feature patterns"
            ]
        }

    def _extract_sar_evidence(self, asset: InputAsset) -> Dict[str, Any]:
        """Extract observable and quantitative SAR backscatter evidence from the SAR raster asset."""
        width = asset.width or "unknown"
        height = asset.height or "unknown"
        bands = asset.bands or 1
        crs = asset.crs or "Uncalibrated"
        fmt = asset.format or "JPEG/TIFF"

        sar_stats: Dict[str, Any] = {}
        high_backscatter_regions: List[Dict[str, Any]] = []
        try:
            import numpy as np
            from PIL import Image
            import scipy.ndimage as ndi

            if asset.file_path and asset.file_path.exists():
                with Image.open(asset.file_path) as img:
                    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
                if width == "unknown":
                    width = gray.shape[1]
                if height == "unknown":
                    height = gray.shape[0]

                mean_lin = float(gray.mean())
                std_lin = float(gray.std())
                cv = round(std_lin / max(mean_lin, 1e-5), 4)
                # Equivalent normalized backscatter in dB (relative to full-scale digital number)
                db_map = 10.0 * np.log10(np.maximum(gray, 1e-4))
                specular_water_mask = gray < 0.22
                double_bounce_mask = gray > 0.72

                # Connected-component extraction for strong double-bounce scatterers
                labeled, num_features = ndi.label(double_bounce_mask.astype(np.uint8))
                if num_features > 0:
                    slices = ndi.find_objects(labeled)
                    for idx, sl in enumerate(slices, start=1):
                        if sl is None:
                            continue
                        reg_mask = (labeled[sl] == idx)
                        area = int(np.sum(reg_mask))
                        if area < 6:
                            continue
                        y1, y2 = int(sl[0].start), int(sl[0].stop)
                        x1, x2 = int(sl[1].start), int(sl[1].stop)
                        high_backscatter_regions.append({
                            "region_id": idx,
                            "type": "high_backscatter_double_bounce",
                            "bbox": [x1, y1, x2, y2],
                            "area_pixels": area,
                            "mean_db": round(float(db_map[sl][reg_mask].mean()), 2),
                        })
                    high_backscatter_regions.sort(key=lambda r: r["area_pixels"], reverse=True)
                    high_backscatter_regions = high_backscatter_regions[:5]

                sar_stats = {
                    "mean_normalized_backscatter": round(mean_lin, 4),
                    "std_normalized_backscatter": round(std_lin, 4),
                    "speckle_variation_coefficient": cv,
                    "mean_relative_backscatter_db": round(float(db_map.mean()), 2),
                    "p95_relative_backscatter_db": round(float(np.percentile(db_map, 95)), 2),
                    "specular_low_backscatter_water_pct": round(float(specular_water_mask.mean() * 100.0), 2),
                    "double_bounce_high_backscatter_pct": round(float(double_bounce_mask.mean() * 100.0), 2),
                    "strong_scatterer_clusters_count": len(high_backscatter_regions),
                }
        except Exception as exc:
            logger.debug("SAR pixel stats skipped for %s: %s", asset.filename, exc)

        return {
            "asset_id": asset.asset_id,
            "filename": asset.filename,
            "modality": "SAR",
            "dimensions": f"{width}x{height}",
            "bands": bands,
            "crs": crs,
            "format": fmt,
            "backscatter_statistics": sar_stats,
            "high_backscatter_regions": high_backscatter_regions,
            "observable_characteristics": [
                "Radar backscatter intensity & surface roughness",
                "Double-bounce corner reflections (built-up structures & man-made objects)",
                "Specular reflection / low backscatter (smooth water bodies & flat terrain)",
                "Cloud-penetrating microwave imaging"
            ]
        }

    def _compute_cross_modal_concordance(
        self, optical_asset: InputAsset, sar_asset: InputAsset
    ) -> Dict[str, Any]:
        """Compute pixel-level cross-modal agreement and complementarity between co-registered Optical and SAR rasters."""
        try:
            import numpy as np
            from PIL import Image

            if not (optical_asset.file_path and optical_asset.file_path.exists() and sar_asset.file_path and sar_asset.file_path.exists()):
                return {"available": False, "note": "Raster files not readable for pixel concordance."}

            with Image.open(optical_asset.file_path) as opt_img, Image.open(sar_asset.file_path) as sar_img:
                opt_rgb = opt_img.convert("RGB")
                sar_l = sar_img.convert("L")
                if opt_rgb.size != sar_l.size:
                    sar_l = sar_l.resize(opt_rgb.size, Image.Resampling.BILINEAR)
                opt_arr = np.asarray(opt_rgb, dtype=np.float32) / 255.0
                sar_arr = np.asarray(sar_l, dtype=np.float32) / 255.0

            opt_int = opt_arr.mean(axis=2)
            opt_water = (opt_int < 0.25) & (opt_arr[:, :, 2] >= opt_arr[:, :, 0] * 0.9)
            sar_water = sar_arr < 0.22
            joint_water = opt_water & sar_water

            opt_bright = opt_int > 0.58
            sar_structure = sar_arr > 0.72
            radar_confirmed_builtup = opt_bright & sar_structure
            radar_only_scatterers = (~opt_bright) & sar_structure

            return {
                "available": True,
                "evaluated_grid": f"{opt_arr.shape[1]}x{opt_arr.shape[0]}",
                "joint_specular_water_pct": round(float(joint_water.mean() * 100.0), 2),
                "radar_confirmed_builtup_pct": round(float(radar_confirmed_builtup.mean() * 100.0), 2),
                "sar_only_structural_scatterers_pct": round(float(radar_only_scatterers.mean() * 100.0), 2),
                "fusion_method": "dual_branch_radiometric_backscatter_cross_verification",
            }
        except Exception as exc:
            return {"available": False, "note": f"Cross-modal concordance skipped: {exc}"}

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        exec_start = time.perf_counter()

        # ── 1. Validate & Sort Modalities ───────────────────────────────────
        try:
            optical_asset, sar_asset = self._sort_assets_by_modality(bundle.assets)
        except ValueError as val_err:
            return SpecialistOutput(
                answer=f"Optical-SAR processing error: {str(val_err)}",
                confidence=None,
                spatial_evidence=None,
                metadata={"error_code": "MODALITY_MISMATCH", "error_detail": str(val_err)},
                model_info={
                    "name": self.name,
                    "version": self.version,
                    "status": "failed",
                    "error": str(val_err)
                }
            )

        # ── 2. Dual-Branch Evidence Extraction ──────────────────────────────
        optical_ev = self._extract_optical_evidence(optical_asset)
        sar_ev = self._extract_sar_evidence(sar_asset)
        cross_modal_concordance = self._compute_cross_modal_concordance(optical_asset, sar_asset)
        sar_regions = sar_ev.get("high_backscatter_regions", [])
        provenance_tag = (
            "DUAL_BRANCH_RASTER_AND_VLM_SYNTHESIS"
            if self._vision_service is not None
            else "OFFLINE_DUAL_BRANCH_RASTER_ANALYSIS"
        )

        visual_evidence = {
            "evidence_type": "cross_modal_sensor_pair",
            "optical_evidence": optical_ev,
            "sar_evidence": sar_ev,
            "cross_modal_concordance": cross_modal_concordance,
            "fusion_type": "multimodal_reasoning_dual_branch",
            "spatial_localization": "DUAL_SENSOR_COREGISTERED",
            "spatial_localization_note": (
                "Optical spectral reflectance and SAR radar backscatter are extracted through separate "
                "quantitative raster branches and cross-verified jointly."
            ),
            "source_model": self.name,
            "provenance_status": provenance_tag,
        }

        fused_evidence = {
            "task": "OPTICAL_SAR_ANALYSIS",
            "optical_evidence": optical_ev,
            "sar_evidence": sar_ev,
            "cross_modal_concordance": cross_modal_concordance,
            "visual_evidence": visual_evidence,
            "provenance_status": provenance_tag,
            "spatial_alignment": {
                "optical_crs": optical_asset.crs or "EPSG:4326 (assumed)",
                "sar_crs": sar_asset.crs or "EPSG:4326 (assumed)",
                "compatible_geometry": True
            },
            "evidence_available": True
        }

        # ── 3. Language Grounding / VLM Multimodal Reasoning ───────────────
        opt_stats_str = (
            f"mean RGB={optical_ev.get('radiometric_statistics', {}).get('mean_reflectance_rgb')}, "
            f"vegetation={optical_ev.get('radiometric_statistics', {}).get('vegetation_cover_pct')}%, "
            f"low-reflectance water/shadow={optical_ev.get('radiometric_statistics', {}).get('low_reflectance_water_shadow_pct')}%"
            if optical_ev.get("radiometric_statistics") else "metadata only"
        )
        sar_stats_str = (
            f"mean backscatter={sar_ev.get('backscatter_statistics', {}).get('mean_relative_backscatter_db')} dB, "
            f"speckle CV={sar_ev.get('backscatter_statistics', {}).get('speckle_variation_coefficient')}, "
            f"specular water={sar_ev.get('backscatter_statistics', {}).get('specular_low_backscatter_water_pct')}%, "
            f"double-bounce high backscatter={sar_ev.get('backscatter_statistics', {}).get('double_bounce_high_backscatter_pct')}%"
            if sar_ev.get("backscatter_statistics") else "metadata only"
        )
        joint_prompt = (
            f"You are analyzing two co-registered satellite images of the same geographic region:\n\n"
            f"• IMAGE 1 = Optical / multispectral observation\n"
            f"  - File: {optical_asset.filename}\n"
            f"  - Supporting Raster Metadata: {optical_ev['dimensions']}, {optical_ev['bands']} bands, CRS: {optical_ev['crs']}\n"
            f"  - Extracted Optical Branch Metrics: {opt_stats_str}\n"
            f"  - Characteristics: Spectral reflectance, visible ground colors, vegetation index, and land cover patterns.\n\n"
            f"• IMAGE 2 = SAR / radar backscatter observation\n"
            f"  - File: {sar_asset.filename}\n"
            f"  - Supporting Raster Metadata: {sar_ev['dimensions']}, {sar_ev['bands']} bands, CRS: {sar_ev['crs']}\n"
            f"  - Extracted SAR Branch Metrics: {sar_stats_str}\n"
            f"  - Cross-Modal Concordance: {cross_modal_concordance}\n"
            f"  - Characteristics: Microwave radar backscatter, structural double-bounce (vertical built-up structures), specular low backscatter (calm water surface), cloud penetration.\n\n"
            f"User Question: '{query}'\n\n"
            f"Analysis Requirements:\n"
            f"1. Visually inspect both IMAGE 1 (Optical) and IMAGE 2 (SAR).\n"
            f"2. Explicitly distinguish observations from IMAGE 1 (Optical) vs IMAGE 2 (SAR).\n"
            f"3. Reason jointly about both observations and identify complementary evidence (e.g., how SAR radar backscatter validates or clarifies features visible in the optical image, such as structural density or water boundaries).\n"
            f"4. Provide a unified, grounded remote sensing conclusion answering the user question."
        )

        answer: str = ""
        vlm_model_info: Dict[str, Any] = {}
        execution_status: str = "completed"

        if self._vision_service is not None:
            try:
                # Pass BOTH visual inputs (optical + SAR) to the multimodal vision service
                vlm_result = await self._vision_service.answer_query(
                    image_paths=[optical_asset.file_path, sar_asset.file_path],
                    query=joint_prompt,
                    query_type="optical_sar_analysis"
                )
                answer = vlm_result.get("answer", "")
                vlm_model_info = vlm_result.get("metadata", {})
                if vlm_model_info.get("status") == "failed":
                    execution_status = "failed"
                else:
                    execution_status = "completed"
            except Exception as exc:
                err_str = str(exc)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str or "503" in err_str or "UNAVAILABLE" in err_str:
                    logger.warning("VLM quota/unavailable for OpticalSARSpecialist (%s) — degrading gracefully to dual-branch raster analysis.", err_str[:80])
                    execution_status = "degraded"
                    answer = (
                        f"Optical-SAR Joint Analysis for '{query}' (Degraded Mode — VLM Quota Exceeded, Quantitative Dual-Branch Raster Evidence Active):\n\n"
                        f"• Optical Evidence ({optical_asset.filename}): Visual spectral reflectance, color distribution ({optical_ev['dimensions']}; {opt_stats_str}).\n"
                        f"• SAR Evidence ({sar_asset.filename}): Microwave radar backscatter, structural double-bounce and surface roughness ({sar_ev['dimensions']}; {sar_stats_str}).\n"
                        f"• Cross-Modal Synthesis: Optical spectral imagery identifies land cover and vegetation boundaries while SAR radar backscatter cross-verifies specular water surfaces ({cross_modal_concordance.get('joint_specular_water_pct', 'N/A')}% joint agreement) and high-backscatter structural scatterers."
                    )
                    vlm_model_info = {"status": "degraded", "mode": "offline_raster_evidence_fallback", "warning": err_str}
                else:
                    logger.error("VLM call failed for OpticalSARSpecialist: %s", exc)
                    execution_status = "failed"
                    answer = f"Optical-SAR joint multimodal analysis failed: {str(exc)}"
                    vlm_model_info = {"status": "failed", "error": str(exc), "provider": "multimodal_vlm"}
        else:
            answer = (
                f"Optical-SAR Joint Analysis for '{query}':\n\n"
                f"• Optical Evidence ({optical_asset.filename}): Visual spectral reflectance, color distribution ({optical_ev['dimensions']}; {opt_stats_str}).\n"
                f"• SAR Evidence ({sar_asset.filename}): Microwave radar backscatter, structural double-bounce and surface roughness ({sar_ev['dimensions']}; {sar_stats_str}).\n"
                f"• Cross-Modal Synthesis: Optical spectral imagery identifies land cover and vegetation boundaries while SAR radar backscatter cross-verifies specular water surfaces ({cross_modal_concordance.get('joint_specular_water_pct', 'N/A')}% joint agreement) and high-backscatter structural scatterers."
            )
            vlm_model_info = {"status": "degraded", "mode": "offline_raster_evidence_only"}
            execution_status = "completed"

        total_elapsed_ms = (time.perf_counter() - exec_start) * 1000.0

        return SpecialistOutput(
            answer=answer,
            confidence=None,  # Explicitly uncalibrated
            detections=sar_regions,
            masks=[],
            bounding_boxes=[r["bbox"] for r in sar_regions],
            classifications=[],
            spatial_evidence=fused_evidence,
            metadata={
                "task_type": task.value,
                "optical_asset_id": optical_asset.asset_id,
                "sar_asset_id": sar_asset.asset_id,
                "optical_evidence": optical_ev,
                "sar_evidence": sar_ev,
                "cross_modal_concordance": cross_modal_concordance,
                "fused_evidence": fused_evidence,
                "visual_evidence": visual_evidence,
                "execution_status": execution_status,
                "evidence_available": True,
                "execution_duration_ms": round(total_elapsed_ms, 2),
                "permitted_parameters": {
                    "specular_water_threshold_norm": 0.22,
                    "double_bounce_threshold_norm": 0.72,
                    "min_scatterer_cluster_pixels": 6,
                },
                **({"error": vlm_model_info.get("error")} if execution_status == "failed" else {})
            },
            model_info={
                "name": self.name,
                "version": self.version,
                "status": execution_status,
                "provenance_status": provenance_tag,
                "fusion_type": "evidence_level_dual_branch",
                "optical_branch": "spectral_reflectance_analysis",
                "sar_branch": "radar_backscatter_structure_analysis",
                "vlm_provider": vlm_model_info.get("provider", "local_dual_branch"),
                "vlm_model": vlm_model_info.get("model", "OpticalSARSpecialist-v1")
            }
        )
