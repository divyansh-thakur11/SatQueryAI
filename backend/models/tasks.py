"""
tasks.py — Formal remote-sensing task representations.

Provides structured task definitions supported by the multi-specialist architecture.
"""
from __future__ import annotations

from enum import Enum


class TaskType(str, Enum):
    VQA = "VQA"
    CAPTIONING = "CAPTIONING"
    GROUNDING = "GROUNDING"
    CHANGE_DETECTION = "CHANGE_DETECTION"
    CHANGE_VQA = "CHANGE_VQA"
    OPTICAL_SAR_ANALYSIS = "OPTICAL_SAR_ANALYSIS"
    LAND_COVER_CLASSIFICATION = "LAND_COVER_CLASSIFICATION"
    GENERAL_ANALYSIS = "GENERAL_ANALYSIS"
