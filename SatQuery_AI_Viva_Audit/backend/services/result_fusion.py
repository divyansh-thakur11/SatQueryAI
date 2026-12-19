"""
result_fusion.py — Result fusion service for combining specialist outputs.

Provides a unified, auditable fusion engine where multiple specialist outputs
(e.g., ChangeFormerV6 masks + ChangeVQA semantic classification, or Grounding
boxes + VQA reasoning) are reconciled with explicit evidence quality and model
provenance policies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from models.execution import SpecialistOutput


@dataclass
class FusedResult:
    """Final result after specialist execution and fusion."""
    answer: str
    confidence: Optional[float] = None
    detections: List[Any] = field(default_factory=list)
    masks: List[Any] = field(default_factory=list)
    bounding_boxes: List[Any] = field(default_factory=list)
    classifications: List[Any] = field(default_factory=list)
    spatial_evidence: Optional[Dict[str, Any]] = None
    visual_evidence: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    specialist_models: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "confidence": self.confidence,
            "detections": self.detections,
            "masks": self.masks,
            "bounding_boxes": self.bounding_boxes,
            "classifications": self.classifications,
            "spatial_evidence": self.spatial_evidence,
            "visual_evidence": self.visual_evidence,
            "metadata": self.metadata,
            "specialist_models": self.specialist_models,
        }


class ResultFusion:
    """
    Layer responsible for aggregating specialist outputs with auditable
    evidence hierarchy and model provenance policies.
    """

    # Provenance and Evidence Hierarchy Policy:
    # 1. AUTHENTIC_SPATIAL_DETECTOR: Dense pixel-level change detector trained on real
    #    remote sensing benchmarks (LEVIR-CD). Directly observes pixel transitions.
    #    Takes evidentiary precedence for spatial occurrence, pixel count, and mask location.
    # 2. SUPPORTING_SEMANTIC_CLASSIFIER: Lightweight classifier trained on synthetic or
    #    surrogate checkpoints with constrained vocabulary (e.g. 12 tokens).
    #    Provides auxiliary semantic labels; treated as lower confidence when in conflict
    #    with dense spatial evidence.
    # 3. QUALITATIVE_VLM: Zero-shot uncalibrated visual-language model; qualitative
    #    interpretation only.
    EVIDENCE_POLICY_NAME = "PROVENANCE_AND_EVIDENCE_HIERARCHY"

    def fuse(
        self,
        specialist_outputs: List[SpecialistOutput],
        default_answer: str = "No answer produced by specialists.",
        is_bitemporal: bool = False,
    ) -> FusedResult:
        if not specialist_outputs:
            if is_bitemporal:
                return self._build_both_unavailable_result(default_answer)
            return FusedResult(answer=default_answer)

        # Check whether any bi-temporal change specialists are involved
        has_cd = any(self._is_change_detection_output(out) for out in specialist_outputs)
        has_vqa = any(self._is_change_vqa_output(out) for out in specialist_outputs)

        if has_cd or has_vqa or is_bitemporal:
            return self._fuse_bitemporal_pipeline(specialist_outputs, default_answer)

        # Single specialist case (e.g., EuroSAT Land Cover, Single-Image VQA, Captioning)
        if len(specialist_outputs) == 1:
            out = specialist_outputs[0]
            model_name = out.model_info.get("name", "unknown_model")
            meta = dict(out.metadata)
            meta["specialists"] = {
                model_name: {
                    "metadata": dict(out.metadata),
                    "model_info": dict(out.model_info),
                    "execution_status": out.metadata.get("execution_status") or out.model_info.get("execution_status", "completed"),
                    "provenance_status": out.model_info.get("provenance_status") or (out.spatial_evidence.get("provenance_status") if out.spatial_evidence else None),
                }
            }

            # Visual evidence extraction
            vis_ev = None
            if out.spatial_evidence and isinstance(out.spatial_evidence, dict) and "visual_evidence" in out.spatial_evidence:
                vis_ev = out.spatial_evidence["visual_evidence"]
            elif meta.get("visual_evidence"):
                vis_ev = meta["visual_evidence"]
            elif out.bounding_boxes:
                vis_ev = {
                    "evidence_type": "spatial_grounding_boxes",
                    "bounding_boxes": out.bounding_boxes,
                    "detections": out.detections,
                    "available": True,
                    "spatial_localization": "AVAILABLE",
                    "source_model": model_name,
                    "provenance_status": out.model_info.get("provenance_status") or "AUTHENTIC_DATA_TRAINED",
                }
            else:
                vis_ev = {
                    "evidence_type": "spatial_grounding_boxes",
                    "bounding_boxes": [],
                    "detections": [],
                    "available": False,
                    "spatial_localization": "UNAVAILABLE",
                    "spatial_localization_note": "Spatial grounding unavailable for this result.",
                    "source_model": model_name,
                    "provenance_status": out.model_info.get("provenance_status") or "AUTHENTIC_DATA_TRAINED",
                }
            meta["visual_evidence"] = vis_ev

            return FusedResult(
                answer=out.answer or default_answer,
                confidence=out.confidence,
                detections=out.detections,
                masks=out.masks,
                bounding_boxes=out.bounding_boxes,
                classifications=out.classifications,
                spatial_evidence=out.spatial_evidence,
                visual_evidence=vis_ev,
                metadata=meta,
                specialist_models=[model_name],
            )

        # General multi-specialist aggregation (e.g. cross-modal or multi-tool workflows)
        return self._fuse_general_multi_specialist(specialist_outputs, default_answer)

    def fuse_bitemporal(
        self,
        cd_out: Optional[SpecialistOutput] = None,
        vqa_out: Optional[SpecialistOutput] = None,
        default_answer: str = "No change analysis could be completed.",
    ) -> FusedResult:
        """Convenience entry point for explicit bi-temporal fusion."""
        outputs: List[SpecialistOutput] = []
        if cd_out is not None:
            outputs.append(cd_out)
        if vqa_out is not None:
            outputs.append(vqa_out)
        return self._fuse_bitemporal_pipeline(outputs, default_answer)

    # ── Specialist Classification Helpers ─────────────────────────────────────

    @staticmethod
    def _is_change_detection_output(out: SpecialistOutput) -> bool:
        name = (out.model_info.get("name") or "").lower()
        tool = (out.metadata.get("tool") or "").lower()
        task = ""
        if out.spatial_evidence and isinstance(out.spatial_evidence, dict):
            task = str(out.spatial_evidence.get("task", "")).upper()
        return (
            "changeformer" in name
            or "changeformer" in tool
            or task == "CHANGE_DETECTION"
            or bool(out.masks)
        )

    @staticmethod
    def _is_change_vqa_output(out: SpecialistOutput) -> bool:
        name = (out.model_info.get("name") or "").lower()
        tool = (out.metadata.get("tool") or "").lower()
        return "changevqa" in name or "changevqa" in tool or "change_vqa" in tool

    @staticmethod
    def _is_output_available(out: Optional[SpecialistOutput]) -> bool:
        if out is None:
            return False
        meta_status = str(out.metadata.get("execution_status", "")).lower()
        model_status = str(out.model_info.get("status", "")).lower()
        if meta_status == "failed" or model_status in ("failed", "unavailable"):
            return False
        if "error_code" in out.metadata or "error" in out.metadata:
            return False
        ans = (out.answer or "").strip().lower()
        if not ans or "unavailable" in ans or "could not be completed" in ans:
            return False
        return True

    # ── Bi-Temporal Pipeline Fusion ───────────────────────────────────────────

    def _fuse_bitemporal_pipeline(
        self,
        specialist_outputs: List[SpecialistOutput],
        default_answer: str,
    ) -> FusedResult:
        """
        Reconcile ChangeFormer and ChangeVQA outputs deterministically using
        evidence quality and model provenance.
        """
        cd_out = next((out for out in specialist_outputs if self._is_change_detection_output(out)), None)
        vqa_out = next((out for out in specialist_outputs if self._is_change_vqa_output(out)), None)

        # Gather shared collections
        all_detections: List[Any] = []
        all_masks: List[Any] = []
        all_boxes: List[Any] = []
        all_classifications: List[Any] = []
        fused_metadata: Dict[str, Any] = {}
        model_names: List[str] = []
        fused_spatial: Dict[str, Any] = {}
        specialists_meta: Dict[str, Any] = {}

        for out in specialist_outputs:
            m_name = out.model_info.get("name") or out.metadata.get("tool") or "specialist"
            if m_name not in model_names:
                model_names.append(m_name)

            specialists_meta[m_name] = {
                "metadata": dict(out.metadata),
                "model_info": dict(out.model_info),
                "execution_status": out.metadata.get("execution_status") or out.model_info.get("execution_status", "completed"),
                "provenance_status": out.model_info.get("provenance_status") or (out.spatial_evidence.get("provenance_status") if out.spatial_evidence else None),
            }

            all_detections.extend(out.detections)
            all_masks.extend(out.masks)
            all_boxes.extend(out.bounding_boxes)
            all_classifications.extend(out.classifications)

            for k, v in out.metadata.items():
                if k not in fused_metadata or fused_metadata[k] is None:
                    fused_metadata[k] = v
                elif isinstance(fused_metadata[k], dict) and isinstance(v, dict):
                    merged = dict(fused_metadata[k])
                    for subk, subv in v.items():
                        if subk not in merged or merged[subk] is None:
                            merged[subk] = subv
                    fused_metadata[k] = merged
                elif v not in (None, "", [], {}):
                    if k not in ("optical_evidence", "sar_evidence", "fused_evidence", "masks", "spatial_evidence") or not fused_metadata.get(k):
                        fused_metadata[k] = v

            if out.spatial_evidence:
                fused_spatial.update(out.spatial_evidence)

        fused_metadata["specialists"] = specialists_meta

        # Evaluate availability
        cd_available = self._is_output_available(cd_out)
        vqa_available = self._is_output_available(vqa_out)

        # Evaluate spatial change presence
        cd_detected_change: Optional[bool] = None
        changed_pct: Optional[float] = None
        changed_pixels: Optional[int] = None
        total_pixels: Optional[int] = None
        grid_sz = 256

        if cd_out and cd_available:
            sp = cd_out.spatial_evidence or {}
            changed_pct = sp.get("changed_pct")
            changed_pixels = sp.get("changed_pixels")
            total_pixels = sp.get("total_pixels")
            grid_sz = sp.get("model_img_size", 256)

            # Spatial change threshold: >= 0.05% or > 0 changed pixels with binary mask
            pct_val = float(changed_pct) if changed_pct is not None else 0.0
            px_val = int(changed_pixels) if changed_pixels is not None else 0
            cd_detected_change = (pct_val >= 0.05) or (px_val > 0 and bool(cd_out.masks))

        # Evaluate semantic change presence
        vqa_detected_change: Optional[bool] = None
        vqa_ans = ""
        if vqa_out and vqa_available:
            vqa_ans = (vqa_out.answer or "").strip()
            vqa_lower = vqa_ans.lower()
            neg_markers = (
                "no change",
                "none",
                "unchanged",
                "no significant change",
                "no changes detected",
                "nothing changed",
                "no differences",
                "no visible change",
            )
            vqa_detected_change = not any(neg in vqa_lower for neg in neg_markers)

        # Model provenance status
        cd_prov = "AUTHENTIC_DATA_TRAINED"
        if cd_out:
            cd_prov = (
                cd_out.model_info.get("provenance_status")
                or (cd_out.spatial_evidence.get("provenance_status") if cd_out.spatial_evidence else None)
                or "AUTHENTIC_DATA_TRAINED"
            )

        vqa_prov = "SYNTHETIC_CHECKPOINT"
        if vqa_out:
            vqa_prov = vqa_out.model_info.get("provenance_status") or "SYNTHETIC_CHECKPOINT"

        # ── Deterministic Case Resolution ─────────────────────────────────────
        status: str
        status_label: str
        conflict_detected: bool
        agreement_code: str
        rationale: str
        final_interpretation: str
        specialist_agreement_text: str
        vqa_section_override: Optional[str] = None

        pct_str = f"{changed_pct:.2f}%" if changed_pct is not None else "N/A"
        px_str = f"{changed_pixels:,} of {total_pixels:,}" if (changed_pixels is not None and total_pixels is not None) else "N/A"

        # CASE 1: ChangeFormer = change, ChangeVQA = no change (Contradiction)
        if cd_available and vqa_available and cd_detected_change and not vqa_detected_change:
            conflict_detected = True
            status = "CONFLICT_DETECTED"
            status_label = "CHANGE DETECTED — SPECIALIST CONFLICT"
            agreement_code = "CONFLICT_SPATIAL_CHANGE_SEMANTIC_NO_CHANGE"
            rationale = (
                "ChangeFormer is an authentic specialist model trained on the LEVIR-CD benchmark "
                "generating an empirical 256×256 binary spatial change mask. ChangeVQA is an auxiliary "
                "classifier trained on synthetic/EuroSAT-derived checkpoints with a constrained 12-token vocabulary. "
                "Higher evidentiary priority is given to authentic spatial detection; ChangeVQA's output is "
                "preserved as an auxiliary interpretation that conflicts with the spatial detector on this sample."
            )
            final_interpretation = (
                f"Significant spatial change was detected between the two images. ChangeFormer identified changes "
                f"across approximately {pct_str} of the model input grid ({px_str} pixels). "
                f"The auxiliary Change-VQA classifier returned '{vqa_ans}', but this result conflicts with the spatial "
                f"detector and is considered lower-confidence and less reliable for this sample because of its "
                f"limited vocabulary and synthetic training domain."
            )
            specialist_agreement_text = (
                f"⚠️ Conflict detected: ChangeFormer detected spatial change ({pct_str} grid coverage), "
                f"while ChangeVQA returned '{vqa_ans}'. Disagreement resolved in favor of authentic ChangeFormer spatial detection."
            )
            vqa_section_override = f"ChangeVQA returned \"{vqa_ans}\". (Auxiliary semantic classifier; conflicts with spatial detector on this sample)."

        # CASE 2: Both agree on change
        elif cd_available and vqa_available and cd_detected_change and vqa_detected_change:
            conflict_detected = False
            status = "AGREEMENT"
            status_label = "CHANGE DETECTED — SPECIALISTS AGREE"
            agreement_code = "AGREED_CHANGE"
            rationale = "Both spatial detector and semantic classifier concordantly identified changes between T1 and T2."
            final_interpretation = (
                f"Change was concordantly confirmed between the two images. ChangeFormer identified spatial changes across "
                f"approximately {pct_str} of the model grid ({px_str} pixels), and ChangeVQA semantically characterized "
                f"the change as '{vqa_ans}'."
            )
            specialist_agreement_text = (
                "✓ Concordant: Both ChangeFormer (spatial detector) and ChangeVQA (language specialist) agree that "
                "change occurred between T1 and T2."
            )
            vqa_section_override = vqa_ans

        # CASE 3: Both agree on no change
        elif cd_available and vqa_available and not cd_detected_change and not vqa_detected_change:
            conflict_detected = False
            status = "AGREEMENT"
            status_label = "NO CHANGE DETECTED — SPECIALISTS AGREE"
            agreement_code = "AGREED_NO_CHANGE"
            rationale = "Both spatial detector and semantic classifier concordantly identified no significant change."
            final_interpretation = (
                f"No significant change was detected between the two images. ChangeFormer detected no significant spatial "
                f"difference ({pct_str} changed pixels), and ChangeVQA concordantly returned '{vqa_ans}'."
            )
            specialist_agreement_text = (
                "✓ Concordant: Both ChangeFormer (spatial detector) and ChangeVQA (language specialist) agree that "
                "no significant change occurred."
            )
            vqa_section_override = vqa_ans

        # CASE 7 (Edge case): ChangeFormer = no change, ChangeVQA = change
        elif cd_available and vqa_available and not cd_detected_change and vqa_detected_change:
            conflict_detected = True
            status = "CONFLICT_DETECTED"
            status_label = "NO SPATIAL CHANGE — SPECIALIST CONFLICT"
            agreement_code = "CONFLICT_SPATIAL_NO_CHANGE_SEMANTIC_CHANGE"
            rationale = (
                "ChangeFormer detected no significant spatial difference, whereas ChangeVQA returned a change description. "
                "Because ChangeFormer provides authentic pixel-level spatial evidence, the absence of spatial change takes "
                "precedence, while acknowledging ChangeVQA's conflicting auxiliary output."
            )
            final_interpretation = (
                f"ChangeFormer detected no significant spatial change across the image grid ({pct_str} changed pixels), "
                f"whereas ChangeVQA returned '{vqa_ans}'. Because ChangeFormer provides authentic pixel-level spatial evidence "
                f"and ChangeVQA is an auxiliary classifier with synthetic training, the absence of spatial change takes "
                f"evidentiary priority, while acknowledging the semantic classifier's conflicting output."
            )
            specialist_agreement_text = (
                f"⚠️ Conflict detected: ChangeFormer detected no spatial change ({pct_str} of grid), "
                f"whereas ChangeVQA returned '{vqa_ans}'. Disagreement resolved in favor of authentic spatial detection evidence."
            )
            vqa_section_override = f"ChangeVQA returned \"{vqa_ans}\". (Auxiliary semantic classifier; conflicts with spatial evidence on this sample)."

        # CASE 4: ChangeFormer unavailable, ChangeVQA available
        elif (not cd_available) and vqa_available:
            conflict_detected = False
            status = "SINGLE_SPECIALIST"
            status_label = "SEMANTIC INTERPRETATION ONLY — SPATIAL SPECIALIST UNAVAILABLE"
            agreement_code = "CHANGEVQA_ONLY"
            rationale = "Spatial detector (ChangeFormer) was unavailable; only auxiliary semantic classifier produced output."
            final_interpretation = (
                f"Auxiliary semantic analysis returned '{vqa_ans}'. Spatial change detection (ChangeFormer) was unavailable, "
                f"so no spatial mask or pixel percentage is present."
            )
            specialist_agreement_text = (
                "ℹ Single specialist available: Semantic classifier (ChangeVQA) executed; spatial change detector was unavailable."
            )
            vqa_section_override = vqa_ans

        # CASE 5: ChangeFormer available, ChangeVQA unavailable
        elif cd_available and (not vqa_available):
            conflict_detected = False
            status = "SINGLE_SPECIALIST"
            status_label = "CHANGE DETECTED — SPATIAL SPECIALIST ONLY" if cd_detected_change else "NO CHANGE DETECTED — SPATIAL SPECIALIST ONLY"
            agreement_code = "CHANGEFORMER_ONLY"
            rationale = "Semantic classifier (ChangeVQA) was unavailable; only spatial detector produced output."
            final_interpretation = (
                f"Spatial change analysis was completed by ChangeFormer ({pct_str} changed area detected). "
                f"Auxiliary ChangeVQA analysis was unavailable."
            )
            specialist_agreement_text = (
                "ℹ Single specialist available: Spatial detector (ChangeFormer) executed; ChangeVQA specialist was unavailable."
            )

        # CASE 6: Both unavailable
        else:
            conflict_detected = False
            status = "UNAVAILABLE"
            status_label = "SPECIALISTS UNAVAILABLE"
            agreement_code = "BOTH_UNAVAILABLE"
            rationale = "Neither the spatial change detector nor the ChangeVQA specialist produced valid output."
            final_interpretation = (
                "Bi-temporal change analysis could not be completed because neither the spatial change detector "
                "nor the Change-VQA specialist produced valid outputs."
            )
            specialist_agreement_text = (
                "⚠️ Unavailable: Both change detection specialists encountered errors or were unavailable."
            )

        # ── Construct Structured Presentation ─────────────────────────────────
        sections: List[str] = [
            f"FINAL INTERPRETATION:\n{final_interpretation}",
            f"SPECIALIST AGREEMENT:\n{specialist_agreement_text}",
        ]

        if cd_out and cd_available and cd_out.answer:
            sections.append(f"MODEL-DETECTED CHANGE:\n{cd_out.answer}")
        elif cd_out and not cd_available and cd_out.answer:
            sections.append(f"MODEL-DETECTED CHANGE (UNAVAILABLE):\n{cd_out.answer}")

        if vqa_out and vqa_available and vqa_section_override:
            sections.append(f"LANGUAGE INTERPRETATION:\n{vqa_section_override}")
        elif vqa_out and not vqa_available and vqa_out.answer:
            sections.append(f"LANGUAGE INTERPRETATION (UNAVAILABLE):\n{vqa_out.answer}")

        if cd_out and cd_available and cd_out.spatial_evidence:
            sp = cd_out.spatial_evidence
            ev_lines = [
                "SPATIAL EVIDENCE:",
                f"- Detected changed area: {pct_str} ({px_str} pixels in {grid_sz}×{grid_sz} model grid).",
                "- Binary change mask generated: pixel value 255 = changed, 0 = unchanged.",
            ]
            if sp.get("geospatial_area_note"):
                ev_lines.append(f"- Note: {sp.get('geospatial_area_note')}")
            sections.append("\n".join(ev_lines))

        combined_answer = "\n\n".join(sections) if sections else default_answer

        # Populate structured metadata
        agreement_meta = {
            "status": status,
            "status_label": status_label,
            "conflict_detected": conflict_detected,
            "agreement_code": agreement_code,
            "resolution_policy": self.EVIDENCE_POLICY_NAME,
            "rationale": rationale,
            "spatial_detected_change": cd_detected_change,
            "semantic_detected_change": vqa_detected_change,
            "spatial_model": {
                "name": cd_out.model_info.get("name") if cd_out else "ChangeFormerV6",
                "provenance_status": cd_prov,
                "available": cd_available,
                "detected_change": cd_detected_change,
                "changed_pct": changed_pct,
                "changed_pixels": changed_pixels,
            },
            "semantic_model": {
                "name": vqa_out.model_info.get("name") if vqa_out else "ChangeVQA",
                "provenance_status": vqa_prov,
                "available": vqa_available,
                "detected_change": vqa_detected_change,
                "raw_answer": vqa_ans if vqa_available else None,
            },
        }

        # Extract visual evidence payload for bi-temporal workflow
        visual_evidence: Optional[Dict[str, Any]] = None
        if cd_out and cd_available and cd_out.spatial_evidence and "visual_evidence" in cd_out.spatial_evidence:
            visual_evidence = dict(cd_out.spatial_evidence["visual_evidence"])
            visual_evidence["conflict_detected"] = conflict_detected
            visual_evidence["status_label"] = status_label
            visual_evidence["specialist_agreement_text"] = specialist_agreement_text
            visual_evidence["available"] = True
        elif cd_out and not cd_available:
            visual_evidence = {
                "evidence_type": "binary_change_mask",
                "available": False,
                "status": "UNAVAILABLE",
                "message": "Visual change mask unavailable.",
                "source_model": "ChangeFormerV6",
                "provenance_status": "AUTHENTIC_DATA_TRAINED",
                "conflict_detected": conflict_detected,
                "status_label": status_label,
                "specialist_agreement_text": specialist_agreement_text,
            }
        else:
            visual_evidence = {
                "evidence_type": "binary_change_mask",
                "available": False,
                "status": "UNAVAILABLE",
                "message": "Visual change mask unavailable.",
                "source_model": "ChangeFormerV6",
                "provenance_status": "AUTHENTIC_DATA_TRAINED",
                "conflict_detected": conflict_detected,
                "status_label": status_label,
                "specialist_agreement_text": specialist_agreement_text,
            }

        fused_metadata["specialist_agreement"] = agreement_meta
        fused_metadata["visual_evidence"] = visual_evidence
        fused_spatial["specialist_conflict"] = conflict_detected
        fused_spatial["agreement_status"] = status
        fused_spatial["status_label"] = status_label
        fused_spatial["visual_evidence"] = visual_evidence

        return FusedResult(
            answer=combined_answer,
            confidence=None,  # Uncalibrated confidence policy: never average disparate models
            detections=all_detections,
            masks=all_masks,
            bounding_boxes=all_boxes,
            classifications=all_classifications,
            spatial_evidence=fused_spatial if fused_spatial else None,
            visual_evidence=visual_evidence,
            metadata=fused_metadata,
            specialist_models=model_names,
        )

    def _build_both_unavailable_result(self, default_answer: str) -> FusedResult:
        agreement_meta = {
            "status": "UNAVAILABLE",
            "status_label": "SPECIALISTS UNAVAILABLE",
            "conflict_detected": False,
            "agreement_code": "BOTH_UNAVAILABLE",
            "resolution_policy": self.EVIDENCE_POLICY_NAME,
            "rationale": "No specialists executed or produced valid outputs.",
            "spatial_detected_change": None,
            "semantic_detected_change": None,
            "spatial_model": {"available": False},
            "semantic_model": {"available": False},
        }
        unavail_visual = {
            "evidence_type": "binary_change_mask",
            "available": False,
            "status": "UNAVAILABLE",
            "message": "Visual change mask unavailable.",
            "source_model": "ChangeFormerV6",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "conflict_detected": False,
            "status_label": "SPECIALISTS UNAVAILABLE",
            "specialist_agreement_text": "⚠️ Unavailable: Both change detection specialists encountered errors or were unavailable.",
        }
        answer = (
            "FINAL INTERPRETATION:\n"
            "Bi-temporal change analysis could not be completed because neither the spatial change detector "
            "nor the Change-VQA specialist produced valid outputs.\n\n"
            "SPECIALIST AGREEMENT:\n"
            "⚠️ Unavailable: Both change detection specialists encountered errors or were unavailable."
        )
        return FusedResult(
            answer=answer,
            confidence=None,
            visual_evidence=unavail_visual,
            metadata={"specialist_agreement": agreement_meta, "visual_evidence": unavail_visual},
            spatial_evidence={"specialist_conflict": False, "agreement_status": "UNAVAILABLE", "visual_evidence": unavail_visual},
        )

    # ── General Multi-Specialist Aggregation ───────────────────────────────────

    def _fuse_general_multi_specialist(
        self,
        specialist_outputs: List[SpecialistOutput],
        default_answer: str,
    ) -> FusedResult:
        answers: List[str] = []
        all_detections: List[Any] = []
        all_masks: List[Any] = []
        all_boxes: List[Any] = []
        all_classifications: List[Any] = []
        fused_metadata: Dict[str, Any] = {}
        model_names: List[str] = []
        fused_spatial: Dict[str, Any] = {}
        specialists_meta: Dict[str, Any] = {}

        for out in specialist_outputs:
            m_name = out.model_info.get("name") or out.metadata.get("tool") or "specialist"
            if m_name not in model_names:
                model_names.append(m_name)

            specialists_meta[m_name] = {
                "metadata": dict(out.metadata),
                "model_info": dict(out.model_info),
                "execution_status": out.metadata.get("execution_status") or out.model_info.get("execution_status", "completed"),
                "provenance_status": out.model_info.get("provenance_status") or (out.spatial_evidence.get("provenance_status") if out.spatial_evidence else None),
            }

            if out.answer:
                answers.append(out.answer)
            all_detections.extend(out.detections)
            all_masks.extend(out.masks)
            all_boxes.extend(out.bounding_boxes)
            all_classifications.extend(out.classifications)

            for k, v in out.metadata.items():
                if k not in fused_metadata or fused_metadata[k] is None:
                    fused_metadata[k] = v
                elif isinstance(fused_metadata[k], dict) and isinstance(v, dict):
                    merged = dict(fused_metadata[k])
                    for subk, subv in v.items():
                        if subk not in merged or merged[subk] is None:
                            merged[subk] = subv
                    fused_metadata[k] = merged
                elif v not in (None, "", [], {}):
                    if k not in ("optical_evidence", "sar_evidence", "fused_evidence", "masks", "spatial_evidence") or not fused_metadata.get(k):
                        fused_metadata[k] = v

            if out.spatial_evidence:
                fused_spatial.update(out.spatial_evidence)

        # Extract visual evidence across specialist outputs if present
        vis_ev = None
        for out in specialist_outputs:
            if out.spatial_evidence and isinstance(out.spatial_evidence, dict) and out.spatial_evidence.get("visual_evidence"):
                vis_ev = out.spatial_evidence["visual_evidence"]
                break
            elif out.metadata.get("visual_evidence"):
                vis_ev = out.metadata["visual_evidence"]
                break

        if vis_ev:
            fused_metadata["visual_evidence"] = vis_ev
            fused_spatial["visual_evidence"] = vis_ev

        fused_metadata["specialists"] = specialists_meta
        combined_answer = "\n\n".join(answers) if answers else default_answer

        return FusedResult(
            answer=combined_answer,
            confidence=None,
            detections=all_detections,
            masks=all_masks,
            bounding_boxes=all_boxes,
            classifications=all_classifications,
            spatial_evidence=fused_spatial if fused_spatial else None,
            visual_evidence=vis_ev,
            metadata=fused_metadata,
            specialist_models=model_names,
        )
