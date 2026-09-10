"""
specialist_registry.py — Registry for remote-sensing specialist models and tools.

Enables dynamic registration, discovery, and lookup of specialists based on
task type, input count, and modalities.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set

from models.assets import Modality
from models.tasks import TaskType
from services.specialist_base import Specialist

logger = logging.getLogger(__name__)


class SpecialistRegistry:
    """Registry maintaining available specialist models and generalist providers."""

    def __init__(self) -> None:
        self._specialists: Dict[str, Specialist] = {}

    def register(self, specialist: Specialist) -> None:
        """Register a new specialist."""
        name = specialist.name.lower().strip()
        if name in self._specialists:
            logger.warning("Overwriting registered specialist '%s'", name)
        self._specialists[name] = specialist
        logger.info("Registered specialist '%s' (v%s)", specialist.name, specialist.version)

    def get(self, name: str) -> Optional[Specialist]:
        """Retrieve a specialist by name."""
        return self._specialists.get(name.lower().strip())

    def find_specialists(
        self,
        task: TaskType,
        modalities: Optional[Set[Modality]] = None,
        input_count: Optional[int] = None,
    ) -> List[Specialist]:
        """
        Find all registered specialists that can handle the given task,
        matching modalities and input count if specified.
        """
        matches: List[Specialist] = []

        for specialist in self._specialists.values():
            if task not in specialist.supported_tasks:
                continue

            if input_count is not None:
                min_in, max_in = specialist.required_input_count
                if not (min_in <= input_count <= max_in):
                    continue

            if modalities:
                # If specialist requires all bundle modalities to be supported
                if not modalities.issubset(specialist.supported_modalities):
                    # Also allow if specialist supports UNKNOWN
                    if Modality.UNKNOWN not in specialist.supported_modalities:
                        continue

            matches.append(specialist)

        return matches

    def list_capabilities(self) -> List[Dict[str, Any]]:
        """Return capabilities for all registered specialists."""
        return [s.get_capabilities() for s in self._specialists.values()]
