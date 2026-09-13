"""
query_router.py — Intent classification and task planning for remote sensing.

Preserves the existing QueryType enum and QueryRouter for 100% backward compatibility,
while adding the formal TaskPlanner that evaluates BOTH input configuration
(bundle type, asset modalities) and natural-language query intent.

Phase 2B-2: Extended _CHANGE_MAP_KEYWORDS to route explicit change-detection queries
to TaskType.CHANGE_DETECTION (handled by ChangeDetectionSpecialist).
"""
from __future__ import annotations

import re
from enum import Enum
from typing import List, Optional, Tuple

from models.assets import InputBundle, InputType, Modality
from models.tasks import TaskType


class QueryType(str, Enum):
    """Legacy query classification categories (preserved for backward compatibility)."""
    DESCRIPTION = "description"
    OBJECT_QUESTION = "object_question"
    COUNT = "count"
    CLASSIFICATION = "classification"
    CHANGE_DETECTION = "change_detection"
    GENERAL_QUESTION = "general_question"


_PATTERNS: List[Tuple[QueryType, List[str]]] = [
    (
        QueryType.CHANGE_DETECTION,
        [
            "change", "changes", "changed", "changing",
            "before and after", "before after", "before", "after",
            "differ", "difference", "differences", "different",
            "temporal", "compare", "comparison", "comparing",
            "construction", "constructed",
            "development", "developed",
            "destruction", "destroyed", "demolition", "demolished",
        ],
    ),
    (
        QueryType.COUNT,
        ["how many", "count", "number of", "quantif"],
    ),
    (
        QueryType.CLASSIFICATION,
        [
            "classify this scene", "dominant scene type", "dominant land cover",
            "classify land cover", "classify land",
            "land cover", "land-cover", "land use", "land-use",
            "what type of land", "type of land", "land type", "what kind of land", "kind of land",
            "what type of area", "type of area", "urban or rural",
            "classify", "classification", "category", "what kind",
            "agricultural", "agriculture", "farming", "farmland", "cropland", "croplands", "crop", "crops",
            "forest", "forestry", "woodland", "woodlands", "woods",
            "residential", "urban", "built-up", "built up", "industrial",
            "vegetation", "pasture", "pastures", "river", "rivers",
            "water body", "water bodies", "waterbody", "sea/lake",
            "highway",
        ],
    ),
    (
        QueryType.DESCRIPTION,
        [
            "describe", "description", "summary", "summarise", "summarize",
            "overview", "caption", "captioning", "captions", "caption this",
            "what is shown", "what does this show", "what is this",
            "scene description", "describe the scene", "describe this scene", "describe scene",
            "scene overview", "scene summary", "scene caption",
        ],
    ),
    (
        QueryType.OBJECT_QUESTION,
        [
            "what objects", "what structures", "what buildings", "what vehicles",
            "what can you see", "what do you see", "what can be seen",
            "object", "objects", "detect", "identify", "locate", "find", "spot", "visible", "presence",
            "is there", "are there", "does it have", "does this have", "does this contain",
            "is this", "are these",
            "what", "where", "how", "does",
        ],
    ),
]


def classify_query(query: str) -> QueryType:
    """Return the most likely QueryType for the given natural-language query."""
    normalised = query.lower()

    for query_type, keywords in _PATTERNS:
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", normalised):
                return query_type

    return QueryType.GENERAL_QUESTION


class QueryRouter:
    """Legacy router class preserved for backward compatibility."""

    def route(self, query: str) -> QueryType:
        """Classify the query and return its type."""
        return classify_query(query)


# Specific keywords for grounding and optical-sar intent
_GROUNDING_KEYWORDS = ["where is", "where are", "locate", "bounding box", "bbox", "coordinates", "pinpoint"]
_CHANGE_MAP_KEYWORDS = [
    # Phase 2A: explicit map/mask-oriented keywords
    "mask", "difference map", "detect change", "segment change", "highlight change",
    # Phase 2B-2: natural change-detection intent — routes to ChangeDetectionSpecialist
    "change detection", "changed areas", "binary mask", "segment changes",
    "change map", "detect changes", "show changes",
    "where changed", "pixel changes", "identify changes", "changed pixels",
    "change analysis",
]
_COMBINED_CHANGE_KEYWORDS = [
    "what changed and where", "where and what", "where changed and what",
    "show changes and describe", "detect and answer", "mask and answer",
]
_CROSS_MODAL_KEYWORDS = ["sar", "radar", "optical", "penetrat", "cloud", "fusion", "cross-modal", "all-weather"]


class TaskPlanner:
    """
    Formal task planning engine.
    
    Determines the formal TaskType by jointly analyzing:
    1. Input bundle configuration (SINGLE, BI_TEMPORAL, CROSS_MODAL)
    2. Asset modalities (optical, SAR, multispectral)
    3. Natural-language query intent
    """

    def plan_task(
        self,
        bundle: InputBundle,
        query: str,
        task_hint: Optional[str] = None,
    ) -> Tuple[TaskType, str]:
        """
        Evaluate bundle + query to determine the target TaskType and rationale.

        Args:
            bundle: The input asset bundle.
            query: Natural-language query string.
            task_hint: Optional explicit task type string supplied by a caller that
                already knows the semantic task (e.g. "vqa", "captioning",
                "referring", "land_cover_classification"). When provided, keyword
                inference is bypassed for SINGLE-image inputs so that benchmark
                adapters can express explicit intent without being overridden by
                incidental keyword matches (e.g. "highway" triggering land-cover
                classification). BI_TEMPORAL and CROSS_MODAL logic is unaffected.

        Returns:
            (TaskType, selection_rationale)
        """
        # ── Task-hint fast-path (SINGLE input only) ─────────────────────────
        # Only short-circuits keyword inference; BI_TEMPORAL / CROSS_MODAL
        # pipelines always use full planning to preserve change-detection routing.
        if task_hint is not None and bundle.input_type == InputType.SINGLE:
            _HINT_MAP = {
                "vqa": TaskType.VQA,
                "captioning": TaskType.CAPTIONING,
                "referring": TaskType.VQA,          # refers to gemini_vlm for description
                "grounding": TaskType.GROUNDING,
                "land_cover_classification": TaskType.LAND_COVER_CLASSIFICATION,
                "land_cover": TaskType.LAND_COVER_CLASSIFICATION,
                "general": TaskType.GENERAL_ANALYSIS,
                "general_analysis": TaskType.GENERAL_ANALYSIS,
            }
            hint_key = task_hint.strip().lower()
            if hint_key in _HINT_MAP:
                mapped_type = _HINT_MAP[hint_key]
                return (
                    mapped_type,
                    f"Task type explicitly provided by caller via task_hint='{task_hint}'. "
                    "Keyword inference bypassed.",
                )

        normalised = query.lower()
        legacy_type = classify_query(query)


        # ── Case A: BI_TEMPORAL Input ───────────────────────────────────────
        if bundle.input_type == InputType.BI_TEMPORAL:
            # Check for combined spatial change detection + semantic VQA intent
            if any(kw in normalised for kw in _COMBINED_CHANGE_KEYWORDS):
                return (
                    TaskType.CHANGE_VQA,
                    "Bi-temporal pair asking for combined spatial change detection and Change VQA.",
                )

            # Check if query is change-oriented
            is_change_query = (
                legacy_type == QueryType.CHANGE_DETECTION or
                any(re.search(r"\b" + re.escape(w) + r"\b", normalised) for w in [
                    "change", "changes", "changed", "before", "after", "difference", "differences",
                    "differ", "altered", "new", "disappeared", "increased", "decreased", "built",
                    "increase", "decrease", "expanded", "grow", "shrink",
                    "construction", "development", "destruction", "demolished", "demolition",
                    "temporal", "compare", "comparison", "appear", "appeared", "disappear", "disappeared"
                ])
            )
            if is_change_query:
                if any(kw in normalised for kw in _CHANGE_MAP_KEYWORDS):
                    return (
                        TaskType.CHANGE_DETECTION,
                        "Bi-temporal pair with change detection/masking query.",
                    )
                return (
                    TaskType.CHANGE_VQA,
                    "Bi-temporal pair asking for combined spatial change detection and Change VQA.",
                )
            
            # If bi-temporal but query is purely descriptive (not asking for change)
            if legacy_type == QueryType.DESCRIPTION:
                return (
                    TaskType.CAPTIONING,
                    "Bi-temporal pair with descriptive query (general area overview).",
                )
            return (
                TaskType.VQA,
                "Bi-temporal pair with visual question answering query.",
            )

        # ── Case B: CROSS_MODAL Input ───────────────────────────────────────
        if bundle.input_type == InputType.CROSS_MODAL:
            modalities = {a.modality for a in bundle.assets}
            has_optical_and_sar = (Modality.OPTICAL in modalities and Modality.SAR in modalities)
            is_cross_modal_query = any(kw in normalised for kw in _CROSS_MODAL_KEYWORDS)

            if has_optical_and_sar or is_cross_modal_query:
                return (
                    TaskType.OPTICAL_SAR_ANALYSIS,
                    "Cross-modal optical and SAR input bundle for multi-sensor analysis.",
                )
            return (
                TaskType.GENERAL_ANALYSIS,
                "Cross-modal input bundle evaluated under general geospatial analysis.",
            )

        # ── Case C: SINGLE Input ────────────────────────────────────────────
        # Check for visual grounding / spatial localization
        if any(kw in normalised for kw in _GROUNDING_KEYWORDS):
            return (
                TaskType.GROUNDING,
                "Single-image input with spatial localization/grounding query.",
            )

        if legacy_type == QueryType.DESCRIPTION:
            return (
                TaskType.CAPTIONING,
                "Single-image input with scene description/captioning query.",
            )

        if legacy_type == QueryType.CLASSIFICATION:
            return (
                TaskType.LAND_COVER_CLASSIFICATION,
                "Single-image input with land cover / land use classification query.",
            )

        if legacy_type == QueryType.CHANGE_DETECTION:
            return (
                TaskType.VQA,
                "Single-image input with change query. Single images lack temporal baselines, routed to general VQA.",
            )

        if legacy_type in (QueryType.OBJECT_QUESTION, QueryType.COUNT):
            return (
                TaskType.VQA,
                "Single-image input with visual question answering query.",
            )

        return (
            TaskType.GENERAL_ANALYSIS,
            "Single-image input with general visual query.",
        )
