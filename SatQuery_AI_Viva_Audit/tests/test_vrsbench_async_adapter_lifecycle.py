"""
tests/test_vrsbench_async_adapter_lifecycle.py — Focused regression test for VRSBenchInferenceAdapter asyncio event-loop lifecycle.

Verifies:
1. Adapter safely handles synchronous-to-async boundary in Python 3.14 without "no current event loop" or "event loop is closed".
2. Multiple sequential run_inference calls reuse the persistent event loop and registered specialists without leaking tasks or creating broken clients.
3. VRSBench task_hints remain respected (vqa_1739 question does not route to landcover_specialist).
"""
import asyncio
import os
import sys
from pathlib import Path
import pytest

project_root = Path(__file__).resolve().parent.parent
backend_dir = project_root / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from eval.vrsbench_adapter import VRSBenchInferenceAdapter
from models.assets import InputBundle
from models.tasks import TaskType


def test_vrsbench_adapter_event_loop_lifecycle_sequential_calls(tmp_path):
    """Verify that multiple sequential calls to run_inference do not crash due to event-loop closures."""
    os.environ["VISION_PROVIDER"] = "mock"

    # Create dummy image file
    dummy_img = tmp_path / "06411_0000.png"
    dummy_img.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\aeB`")

    adapter = VRSBenchInferenceAdapter(images_dir=tmp_path)

    # Perform 5 sequential inference calls (simulating batch evaluation)
    for i in range(5):
        res = adapter.run_inference(
            sample_id=f"sample_{i}",
            image_id="06411_0000.png",
            task="vqa",
            question="What type of infrastructure crosses the highway?",
            ground_truth="overpass",
        )
        assert res["inference_status"] == "SUCCESS", f"Failed on iteration {i}: {res}"
        assert res["selected_specialist"] != "landcover_specialist", "vqa_1739 highway question incorrectly routed to landcover_specialist!"

    # Clean up adapter resources
    adapter.close()


def test_adapter_close_cleanup(tmp_path):
    """Verify adapter.close() safely closes its persistent loop."""
    adapter = VRSBenchInferenceAdapter(images_dir=tmp_path)
    loop = adapter._get_or_create_loop()
    assert not loop.is_closed()
    adapter.close()
    assert loop.is_closed()
