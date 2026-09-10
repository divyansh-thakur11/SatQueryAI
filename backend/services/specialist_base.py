"""
specialist_base.py — Abstract interface and protocol for all specialist models/tools.

Enables modular integration of future specialist models (Change Detection,
RS-VQA, Grounding, Optical-SAR Fusion, Land-Cover Classifier).
"""
from __future__ import annotations

import abc
from typing import Any, Dict, Optional, Set, Tuple

from models.assets import InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType


class Specialist(abc.ABC):
    """
    Contract that every specialist tool or model must implement.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Unique identifier name for the specialist."""

    @property
    @abc.abstractmethod
    def version(self) -> str:
        """Model/tool version string."""

    @property
    @abc.abstractmethod
    def supported_tasks(self) -> Set[TaskType]:
        """Set of TaskTypes this specialist can perform."""

    @property
    @abc.abstractmethod
    def supported_modalities(self) -> Set[Modality]:
        """Set of Modality types this specialist accepts."""

    @property
    @abc.abstractmethod
    def required_input_count(self) -> Tuple[int, int]:
        """(min_inputs, max_inputs) required by this specialist."""

    @property
    @abc.abstractmethod
    def output_type(self) -> str:
        """Primary output representation (e.g. 'text', 'detections', 'mask', 'fused')."""

    @abc.abstractmethod
    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        """
        Asynchronously execute the specialist on the given bundle and query.
        
        Must return a structured SpecialistOutput.
        Never fabricate confidence or detections.
        """

    def get_capabilities(self) -> Dict[str, Any]:
        """Return a structured summary of specialist capabilities."""
        min_in, max_in = self.required_input_count
        return {
            "name": self.name,
            "version": self.version,
            "supported_tasks": [t.value for t in self.supported_tasks],
            "supported_modalities": [m.value for m in self.supported_modalities],
            "required_input_count": {"min": min_in, "max": max_in},
            "output_type": self.output_type,
        }
