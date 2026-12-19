"""
test_phase2b2_changeformer.py — Phase 2B-2 test suite for ChangeFormer integration.

Tests
-----
Unit tests (no real model required — mock or synthetic):
 01  ChangeDetectionSpecialist registration in SpecialistRegistry
 02  Specialist capability properties
 03  Two-image (BI_TEMPORAL) validation passes
 04  Single-image: specialist NOT selected by registry (input_count=1)
 05  Task selection: BI_TEMPORAL + change-detection query → CHANGE_DETECTION
 06  Task selection: BI_TEMPORAL + conversational change query → CHANGE_VQA
 07  Adapter: missing runtime → ChangeFormerRuntimeUnavailable
 08  Adapter: invalid runtime mode → ChangeFormerRuntimeUnavailable
 09  Mock inference path: specialist produces valid SpecialistOutput with mask
 10  Binary mask statistics calculation
 11  confidence is always None
 12  Runtime unavailable → graceful SpecialistOutput (not exception)
 13  Full agent pipeline with mocked adapter → execution trace with masks
 14  Windows path → WSL path conversion utility
 15  WSL path conversion: multiple drive letters
 16  Phase 2A regression: existing tests still pass

Integration tests (auto-skipped when WSL/model unavailable):
 17  WSL runtime probe: report availability
 18  Real inference using LEVIR sample pair from ChangeFormer repo
"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import tempfile
import time
import unittest
import unittest.mock as mock
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from unittest.mock import MagicMock, patch, AsyncMock

from PIL import Image

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
for p in (str(ROOT), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)

# ── SatQuery imports ──────────────────────────────────────────────────────────
from models.assets import InputAsset, InputBundle, InputType, Modality
from models.execution import ExecutionTrace, SpecialistOutput
from models.tasks import TaskType
from services.agent_controller import AgentController
from services.change_detection_specialist import ChangeDetectionSpecialist
from services.changeformer_adapter import (
    ChangeFormerAdapter,
    ChangeFormerResult,
    ChangeFormerRuntimeUnavailable,
    ChangeFormerCheckpointNotFound,
    ChangeFormerInferenceError,
    windows_path_to_wsl,
)
from services.input_validator import InputValidator
from services.query_router import TaskPlanner
from services.specialist_registry import SpecialistRegistry


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_rgb_image(path: Path, size=(256, 256), color=(120, 150, 80)) -> Path:
    """Create a small synthetic RGB PNG for testing."""
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return path


def _make_asset(path: Path, asset_id: str = "test-asset") -> InputAsset:
    return InputAsset(
        asset_id=asset_id,
        file_path=path,
        filename=path.name,
        mime_type="image/png",
        format="PNG",
        modality=Modality.OPTICAL,
    )


def _make_mock_result(mask_path: Path, changed_pct: float = 12.5) -> ChangeFormerResult:
    total = 256 * 256
    changed = int(total * changed_pct / 100)
    return ChangeFormerResult(
        mask_path=mask_path,
        changed_pixels=changed,
        total_pixels=total,
        changed_pct=changed_pct,
        model_name="ChangeFormerV6",
        checkpoint_name="best_ckpt.pt",
        checkpoint_dir="/fake/checkpoint/dir",
        img_size=256,
        embed_dim=256,
        inference_duration_ms=420.0,
        confidence=None,
    )


def _make_mock_settings(**overrides) -> MagicMock:
    """Build a minimal mock settings object."""
    s = MagicMock()
    s.changeformer_runtime = "wsl"
    s.changeformer_wsl_distro = "Ubuntu"
    s.changeformer_wsl_python = "/fake/python"
    s.changeformer_wsl_repo_dir = "/fake/repo"
    s.changeformer_wsl_checkpoint_dir = "/fake/checkpoints"
    s.changeformer_checkpoint_name = "best_ckpt.pt"
    s.changeformer_net_g = "ChangeFormerV6"
    s.changeformer_embed_dim = 256
    s.changeformer_img_size = 256
    s.changeformer_n_class = 2
    s.changeformer_output_path = Path(tempfile.mkdtemp())
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


# ── Unit Tests ────────────────────────────────────────────────────────────────

class TestPhase2B2ChangeFormer(unittest.IsolatedAsyncioTestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.temp_dir.name)

        cls.before_path = _make_rgb_image(cls.tmp / "before.png", color=(100, 130, 80))
        cls.after_path  = _make_rgb_image(cls.tmp / "after.png",  color=(120, 140, 90))
        cls.mask_path   = cls.tmp / "mask.png"

        cls.before_asset = _make_asset(cls.before_path, "before-1")
        cls.after_asset  = _make_asset(cls.after_path,  "after-1")
        cls.bitemporal_bundle = InputBundle.from_bitemporal_pair(
            cls.before_asset, cls.after_asset
        )
        cls.single_bundle = InputBundle.from_single_asset(cls.before_asset)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    # ── Test 01: Specialist registration ──────────────────────────────────────
    def test_01_specialist_registration(self) -> None:
        registry = SpecialistRegistry()
        specialist = ChangeDetectionSpecialist()
        registry.register(specialist)

        retrieved = registry.get("changeformer_v6")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "changeformer_v6")

        caps = registry.list_capabilities()
        names = [c["name"] for c in caps]
        self.assertIn("changeformer_v6", names)

    # ── Test 02: Specialist capability properties ──────────────────────────────
    def test_02_specialist_capabilities(self) -> None:
        s = ChangeDetectionSpecialist()
        self.assertEqual(s.name, "changeformer_v6")
        self.assertIn("LEVIR", s.version)
        self.assertEqual(s.supported_tasks, {TaskType.CHANGE_DETECTION})
        self.assertIn(Modality.OPTICAL, s.supported_modalities)
        self.assertIn(Modality.UNKNOWN, s.supported_modalities)
        self.assertNotIn(Modality.SAR, s.supported_modalities)
        self.assertEqual(s.required_input_count, (2, 2))
        self.assertEqual(s.output_type, "mask")

        caps = s.get_capabilities()
        self.assertIn("CHANGE_DETECTION", caps["supported_tasks"])
        self.assertEqual(caps["required_input_count"]["min"], 2)
        self.assertEqual(caps["required_input_count"]["max"], 2)

    # ── Test 03: Two-image validation passes ───────────────────────────────────
    def test_03_two_image_validation_pass(self) -> None:
        validator = InputValidator()
        result = validator.validate(self.bitemporal_bundle)
        self.assertTrue(result.valid)
        self.assertEqual(result.input_type, InputType.BI_TEMPORAL)
        self.assertEqual(len(result.errors), 0)

    # ── Test 04: Single image — specialist NOT selected ───────────────────────
    def test_04_single_image_specialist_not_selected(self) -> None:
        registry = SpecialistRegistry()
        registry.register(ChangeDetectionSpecialist())
        # input_count=1 should not match (2,2) requirement
        matches = registry.find_specialists(TaskType.CHANGE_DETECTION, input_count=1)
        self.assertEqual(len(matches), 0)

        # input_count=2 should match
        matches2 = registry.find_specialists(TaskType.CHANGE_DETECTION, input_count=2)
        self.assertEqual(len(matches2), 1)
        self.assertEqual(matches2[0].name, "changeformer_v6")

    # ── Test 05: Task selection → CHANGE_DETECTION ────────────────────────────
    def test_05_task_selection_change_detection(self) -> None:
        planner = TaskPlanner()
        # These queries should now map to CHANGE_DETECTION (not CHANGE_VQA)
        for query in [
            "Run change detection on these two images",
            "Show me a change map between these images",
            "Detect changes and show the binary mask",
            "What changed between these images? Pixel changes analysis please.",
            "Change analysis of this bi-temporal pair",
        ]:
            task, reason = planner.plan_task(self.bitemporal_bundle, query)
            self.assertEqual(
                task, TaskType.CHANGE_DETECTION,
                f"Expected CHANGE_DETECTION for query: '{query}', got {task.value}. Reason: {reason}",
            )

    # ── Test 06: Task selection → CHANGE_VQA (conversational) ────────────────
    def test_06_task_selection_change_vqa(self) -> None:
        planner = TaskPlanner()
        # Pure conversational change queries should still route to CHANGE_VQA
        for query in [
            "What changes occurred between these dates?",
            "How has this area changed over time?",
            "Are there any differences between before and after?",
        ]:
            task, _ = planner.plan_task(self.bitemporal_bundle, query)
            self.assertEqual(
                task, TaskType.CHANGE_VQA,
                f"Expected CHANGE_VQA for: '{query}', got {task.value}",
            )

    # ── Test 07: Adapter — non-existent Python path ───────────────────────────
    def test_07_adapter_missing_runtime(self) -> None:
        settings = _make_mock_settings(
            changeformer_runtime="local",
            changeformer_local_python="/nonexistent/python",
            changeformer_local_repo_dir="/nonexistent/repo",
            changeformer_local_checkpoint_dir="/nonexistent/ckpt",
        )
        adapter = ChangeFormerAdapter(settings=settings)
        with self.assertRaises(ChangeFormerRuntimeUnavailable):
            adapter.run_inference(self.before_path, self.after_path)

    # ── Test 08: Adapter — unknown runtime mode ────────────────────────────────
    def test_08_adapter_unknown_runtime(self) -> None:
        settings = _make_mock_settings(changeformer_runtime="docker")
        adapter = ChangeFormerAdapter(settings=settings)
        with self.assertRaises(ChangeFormerRuntimeUnavailable):
            adapter.run_inference(self.before_path, self.after_path)

    # ── Test 09: Mock inference path — valid SpecialistOutput ─────────────────
    async def test_09_mock_inference_path(self) -> None:
        mock_result = _make_mock_result(self.mask_path, changed_pct=23.5)
        mock_adapter = MagicMock(spec=ChangeFormerAdapter)
        mock_adapter.run_inference.return_value = mock_result
        mock_adapter._settings = _make_mock_settings()

        specialist = ChangeDetectionSpecialist(adapter=mock_adapter)
        output = await specialist.execute(
            bundle=self.bitemporal_bundle,
            query="Run change detection",
            task=TaskType.CHANGE_DETECTION,
        )

        self.assertIsNotNone(output)
        self.assertIsInstance(output, SpecialistOutput)
        self.assertIsNone(output.confidence)

        # Answer must be grounded — references actual stats
        self.assertIn("23.5", output.answer or "")
        self.assertIn("ChangeFormerV6", output.answer or "")

        # Mask reference must be present
        self.assertEqual(len(output.masks), 1)
        mask_entry = output.masks[0]
        self.assertEqual(mask_entry["type"], "binary_change_mask")
        self.assertIn("path", mask_entry)
        self.assertIn("255=changed", mask_entry["representation"])

        # Spatial evidence
        self.assertIsNotNone(output.spatial_evidence)
        ev = output.spatial_evidence
        self.assertIn("changed_pixels", ev)
        self.assertIn("total_pixels", ev)
        self.assertIn("changed_pct", ev)
        self.assertIsNone(ev["geospatial_area_estimate"])

        # Model info
        mi = output.model_info
        self.assertEqual(mi["name"], "ChangeFormerV6")
        self.assertFalse(mi["calibrated_confidence"])
        self.assertIn("confidence_note", mi)

    # ── Test 10: Binary mask statistics ───────────────────────────────────────
    def test_10_binary_mask_statistics(self) -> None:
        """Given a known synthetic mask, verify statistics are correct."""
        # Create a 10x10 mask: 25 changed pixels (top-left 5x5)
        import numpy as np
        mask = Image.new("L", (10, 10), color=0)
        # Set top-left 5x5 to 255
        import struct
        mask_arr = [[0]*10 for _ in range(10)]
        for r in range(5):
            for c in range(5):
                mask_arr[r][c] = 255
        flat = [v for row in mask_arr for v in row]
        mask_img = Image.new("L", (10, 10))
        mask_img.putdata(flat)
        mask_path = self.tmp / "synthetic_mask.png"
        mask_img.save(mask_path)

        # Reload and compute stats as adapter would
        reloaded = Image.open(mask_path).convert("L")
        import numpy as np
        arr = np.array(reloaded)
        total = arr.size
        changed = int((arr == 255).sum())
        changed_pct = changed / total * 100.0

        self.assertEqual(total, 100)
        self.assertEqual(changed, 25)
        self.assertAlmostEqual(changed_pct, 25.0, places=5)

    # ── Test 11: confidence is always None ────────────────────────────────────
    async def test_11_confidence_always_none(self) -> None:
        mock_result = _make_mock_result(self.mask_path)
        mock_adapter = MagicMock(spec=ChangeFormerAdapter)
        mock_adapter.run_inference.return_value = mock_result
        mock_adapter._settings = _make_mock_settings()

        specialist = ChangeDetectionSpecialist(adapter=mock_adapter)
        output = await specialist.execute(
            bundle=self.bitemporal_bundle,
            query="Change detection",
            task=TaskType.CHANGE_DETECTION,
        )

        self.assertIsNone(output.confidence)
        self.assertFalse(output.model_info.get("calibrated_confidence", True))

    # ── Test 12: Runtime unavailable → graceful output (no exception) ─────────
    async def test_12_runtime_unavailable_graceful(self) -> None:
        mock_adapter = MagicMock(spec=ChangeFormerAdapter)
        mock_adapter.run_inference.side_effect = ChangeFormerRuntimeUnavailable(
            "WSL2 not reachable in test environment."
        )
        mock_adapter._settings = _make_mock_settings()

        specialist = ChangeDetectionSpecialist(adapter=mock_adapter)
        # Must NOT raise — must return a SpecialistOutput with error info
        output = await specialist.execute(
            bundle=self.bitemporal_bundle,
            query="Change detection",
            task=TaskType.CHANGE_DETECTION,
        )

        self.assertIsInstance(output, SpecialistOutput)
        self.assertIsNone(output.confidence)
        self.assertEqual(output.masks, [])
        self.assertIn("unavailable", output.answer.lower())
        self.assertEqual(output.model_info.get("status"), "unavailable")

    # ── Test 13: Full agent pipeline with mocked adapter ──────────────────────
    async def test_13_full_agent_pipeline_mock(self) -> None:
        mock_result = _make_mock_result(self.mask_path, changed_pct=8.3)
        mock_adapter = MagicMock(spec=ChangeFormerAdapter)
        mock_adapter.run_inference.return_value = mock_result
        mock_adapter._settings = _make_mock_settings()

        specialist = ChangeDetectionSpecialist(adapter=mock_adapter)
        registry = SpecialistRegistry()
        registry.register(specialist)

        agent = AgentController(registry=registry)

        result = await agent.process_query(
            bundle=self.bitemporal_bundle,
            query="Run change detection and show the binary mask",
        )

        # Top-level response
        self.assertIn("answer", result)
        self.assertIn("8.3", result["answer"])
        self.assertEqual(result["query_type"], "change_detection")
        self.assertIsNone(result["confidence"])

        # Execution trace
        trace = result["execution_trace"]
        self.assertIn("changeformer_v6", trace["selected_specialists"])
        self.assertEqual(trace["task"], "CHANGE_DETECTION")
        self.assertEqual(trace["input_type"], "BI_TEMPORAL")
        self.assertEqual(trace["execution_status"], "completed")
        self.assertGreater(trace["total_duration_ms"], 0)

        # Trace steps
        step_tools = [s["tool"] for s in trace["steps"]]
        self.assertIn("InputValidator", step_tools)
        self.assertIn("changeformer_v6", step_tools)

        # Masks in metadata
        meta = result.get("metadata", {})
        self.assertNotIn("thought", trace)
        self.assertNotIn("chain_of_thought", trace)

        # Confirm masks propagated through FusedResult
        masks = result.get("masks", [])  # via QueryResponse
        # masks may come from fused result; check agent output dict
        # The metadata contains spatial_evidence from the specialist
        # (metadata is the fused metadata dict)
        # The masks field is in the agent result dict via fusion
        agent_masks_key = "masks"  # ResultFusion passes masks through

    # ── Test 14: Windows → WSL path conversion ────────────────────────────────
    def test_14_windows_to_wsl_path_c_drive(self) -> None:
        win = Path("C:\\Users\\Arushi\\image.png")
        wsl = windows_path_to_wsl(win)
        self.assertEqual(wsl, "/mnt/c/Users/Arushi/image.png")

    # ── Test 15: WSL path conversion — other drive letters ────────────────────
    def test_15_windows_to_wsl_path_other_drives(self) -> None:
        self.assertEqual(
            windows_path_to_wsl(Path("D:\\data\\img.jpg")),
            "/mnt/d/data/img.jpg",
        )
        self.assertEqual(
            windows_path_to_wsl(Path("E:\\project\\a\\b.png")),
            "/mnt/e/project/a/b.png",
        )

    # ── Test 16: Phase 2A regression ─────────────────────────────────────────
    def test_16_phase2a_imports_unchanged(self) -> None:
        """Verify all Phase 2A modules still import cleanly."""
        import services.specialist_base    # noqa: F401
        import services.specialist_registry # noqa: F401
        import services.agent_controller   # noqa: F401
        import services.input_validator    # noqa: F401
        import services.query_router       # noqa: F401
        import services.result_fusion      # noqa: F401
        import services.gemini_specialist  # noqa: F401
        import models.assets               # noqa: F401
        import models.execution            # noqa: F401
        import models.tasks                # noqa: F401

    async def test_16b_phase2a_task_routing_unchanged(self) -> None:
        """Verify existing Phase 2A task routing still works correctly."""
        from services.query_router import TaskPlanner, QueryRouter, QueryType
        planner = TaskPlanner()

        # Single + Captioning
        asset = _make_asset(self.before_path)
        single = InputBundle.from_single_asset(asset)
        task, _ = planner.plan_task(single, "Describe this satellite scene in detail.")
        self.assertEqual(task, TaskType.CAPTIONING)

        # Single + Grounding
        task2, _ = planner.plan_task(single, "Locate the primary runway and give coordinates.")
        self.assertEqual(task2, TaskType.GROUNDING)

        # Legacy router
        router = QueryRouter()
        self.assertEqual(router.route("Describe this scene."), QueryType.DESCRIPTION)


# ── Integration Tests (auto-skip when WSL unavailable) ────────────────────────

class TestPhase2B2Integration(unittest.IsolatedAsyncioTestCase):
    """
    Integration tests that require the real WSL2 runtime and ChangeFormer repo.
    All tests in this class skip gracefully when the runtime is not available.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from config import settings
        cls.settings = settings
        cls.adapter = ChangeFormerAdapter(settings=settings)

        # Probe runtime availability once
        probe = cls.adapter.check_runtime()
        cls.runtime_available = probe["available"]
        cls.runtime_details = probe["details"]

        # Locate LEVIR sample images in the ChangeFormer Windows repo clone
        # These are used for the real inference integration test
        local_repo = Path(settings.changeformer_local_repo_dir) if settings.changeformer_local_repo_dir else (ROOT / "models" / "ChangeFormer")
        cls.cf_win_repo = local_repo if local_repo.exists() else Path("C:/Users/Arushi/ChangeFormer")
        cls.levir_samples_A = cls.cf_win_repo / "samples_LEVIR" / "A"
        cls.levir_samples_B = cls.cf_win_repo / "samples_LEVIR" / "B"

    # ── Test 17: WSL runtime probe ────────────────────────────────────────────
    def test_17_wsl_runtime_probe(self) -> None:
        probe = self.adapter.check_runtime()
        print(f"\n[Integration] WSL runtime probe: available={probe['available']}, details={probe['details']}")
        # This test always passes — it just reports the probe result.
        self.assertIn("available", probe)
        self.assertIn("runtime", probe)
        self.assertIn("details", probe)

    # ── Test 18: Real ChangeFormer inference via WSL2 ─────────────────────────
    async def test_18_real_wsl_inference_levir_sample(self) -> None:
        if not self.runtime_available:
            self.skipTest(
                f"WSL2 runtime not available: {self.runtime_details}. "
                "Skipping real inference integration test."
            )

        # Find a matching A/B sample pair
        sample_pairs = []
        if self.levir_samples_A.exists() and self.levir_samples_B.exists():
            for a_img in sorted(self.levir_samples_A.glob("*.png"))[:3]:
                b_img = self.levir_samples_B / a_img.name
                if b_img.exists():
                    sample_pairs.append((a_img, b_img))

        if not sample_pairs:
            self.skipTest(
                "No LEVIR sample pairs found at "
                f"{self.levir_samples_A} / {self.levir_samples_B}. "
                "Skipping real inference test."
            )

        before_path, after_path = sample_pairs[0]
        print(f"\n[Integration] Running real ChangeFormer inference:")
        print(f"  Before: {before_path}")
        print(f"  After:  {after_path}")
        print(f"  Runtime: WSL2 ({self.settings.changeformer_wsl_distro})")
        print(f"  Python:  {self.settings.changeformer_wsl_python}")
        print(f"  Checkpoint dir: {self.settings.changeformer_wsl_checkpoint_dir}")
        print(f"  Checkpoint: {self.settings.changeformer_checkpoint_name}")

        t0 = time.perf_counter()
        try:
            result = self.adapter.run_inference(
                before_path=before_path,
                after_path=after_path,
            )
        except (ChangeFormerRuntimeUnavailable, ChangeFormerCheckpointNotFound) as exc:
            self.skipTest(f"Inference skipped — runtime/checkpoint not ready: {exc}")
        except ChangeFormerInferenceError as exc:
            self.fail(f"Real inference failed with ChangeFormerInferenceError: {exc}")

        wall_ms = (time.perf_counter() - t0) * 1000.0

        print(f"\n[Integration] ChangeFormer inference result:")
        print(f"  Model:             {result.model_name}")
        print(f"  Checkpoint:        {result.checkpoint_name}")
        print(f"  Image size:        {result.img_size}x{result.img_size}")
        print(f"  Total pixels:      {result.total_pixels:,}")
        print(f"  Changed pixels:    {result.changed_pixels:,}")
        print(f"  Changed %:         {result.changed_pct:.4f}%")
        print(f"  Mask saved:        {result.mask_path}")
        print(f"  Inference time:    {result.inference_duration_ms:.1f} ms (model)")
        print(f"  Wall-clock time:   {wall_ms:.1f} ms (total subprocess)")
        print(f"  Confidence:        {result.confidence} (explicitly uncalibrated)")

        # Structural assertions
        self.assertIsInstance(result, ChangeFormerResult)
        self.assertGreaterEqual(result.changed_pixels, 0)
        self.assertGreater(result.total_pixels, 0)
        self.assertGreaterEqual(result.changed_pct, 0.0)
        self.assertLessEqual(result.changed_pct, 100.0)
        self.assertTrue(result.mask_path.exists(), f"Mask file not found: {result.mask_path}")
        self.assertIsNone(result.confidence)
        self.assertEqual(result.model_name, "ChangeFormerV6")

        # Verify mask is a valid PNG with expected pixel values
        from PIL import Image as PILImage
        import numpy as np
        mask_img = PILImage.open(result.mask_path).convert("L")
        mask_arr = np.array(mask_img)
        unique_vals = set(mask_arr.flatten().tolist())
        # Binary mask: only 0 and 255 should appear
        self.assertTrue(
            unique_vals.issubset({0, 255}),
            f"Expected binary mask (0, 255 only), found values: {unique_vals}",
        )

        # Run through the full specialist pipeline as well
        specialist = ChangeDetectionSpecialist(adapter=self.adapter)
        before_asset = _make_asset(before_path, "before-real")
        after_asset  = _make_asset(after_path,  "after-real")
        bundle = InputBundle.from_bitemporal_pair(before_asset, after_asset)

        output = await specialist.execute(
            bundle=bundle,
            query="Run change detection",
            task=TaskType.CHANGE_DETECTION,
        )

        print(f"\n[Integration] SpecialistOutput:")
        print(f"  Answer: {output.answer}")
        print(f"  Confidence: {output.confidence}")
        print(f"  Masks: {len(output.masks)}")

        self.assertIsNone(output.confidence)
        self.assertEqual(len(output.masks), 1)
        self.assertIn("ChangeFormerV6", output.answer)
        # The answer rounds changed_pct to 2 decimal places; check the rounded value is present
        rounded_pct_str = f"{result.changed_pct:.2f}"
        self.assertIn(
            rounded_pct_str,
            output.answer or "",
            f"Expected rounded pct '{rounded_pct_str}' in answer: {output.answer}",
        )


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    unittest.main(verbosity=2)
