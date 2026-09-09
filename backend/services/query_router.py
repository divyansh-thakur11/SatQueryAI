"""
query_router.py — Intent classification for incoming natural-language queries.

The router classifies each query into a semantic category so that, in the
future, specialised models can be dispatched per category (e.g. a dedicated
object-detection model for 'object_question' or a change-detection model
for 'change_detection').

For the MVP, the classification is rule-based keyword matching.  Replace or
augment with an ML classifier later without changing the interface.
"""
from __future__ import annotations

import re
from enum import Enum


class QueryType(str, Enum):
    DESCRIPTION = "description"
    OBJECT_QUESTION = "object_question"
    COUNT = "count"
    CLASSIFICATION = "classification"
    CHANGE_DETECTION = "change_detection"
    GENERAL_QUESTION = "general_question"


# Keyword patterns mapped to query types (order matters — first match wins)
_PATTERNS: list[tuple[QueryType, list[str]]] = [
    (
        QueryType.CHANGE_DETECTION,
        ["change", "before", "after", "differ", "difference", "temporal", "compare"],
    ),
    (
        QueryType.COUNT,
        ["how many", "count", "number of", "quantif"],
    ),
    (
        QueryType.OBJECT_QUESTION,
        ["what objects", "what structures", "what buildings", "what vehicles",
         "object", "detect", "identify", "locate", "find", "spot", "visible"],
    ),
    (
        QueryType.CLASSIFICATION,
        ["classify", "classification", "land use", "land-use", "land cover",
         "urban or rural", "category", "type of area", "what kind"],
    ),
    (
        QueryType.DESCRIPTION,
        ["describe", "description", "summary", "summarise", "summarize",
         "overview", "what is this", "what does this show"],
    ),
]


def classify_query(query: str) -> QueryType:
    """
    Return the most likely QueryType for the given natural-language query.

    Falls back to GENERAL_QUESTION when no keyword pattern matches.
    """
    normalised = query.lower()

    for query_type, keywords in _PATTERNS:
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", normalised):
                return query_type

    return QueryType.GENERAL_QUESTION


class QueryRouter:
    """
    Thin routing layer.

    Currently only classifies queries.  In a later iteration this class will
    select and invoke the appropriate specialised model or agent based on
    the classified type.
    """

    def route(self, query: str) -> QueryType:
        """Classify the query and return its type."""
        return classify_query(query)
