import os
import sys
import json
import pytest
import torch
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from cdvqa.dataset import CDVQATokenizer, CDVQAAnswerVocab, CDVQADataset
from cdvqa.model import LightweightCDVQA
from cdvqa.train import train
from cdvqa.inference import CDVQAInference, ModelNotConfiguredError
from services.change_vqa_adapter import ChangeVQAAdapter
from services.change_vqa_specialist import ChangeVQASpecialist
from services.specialist_registry import SpecialistRegistry
from services.gemini_specialist import GeminiSpecialist
from models.tasks import TaskType
from models.assets import Modality

def test_real_dataset_manifest():
    manifest_path = Path("data/raw/cdvqa/manifest.json")
    assert manifest_path.exists(), "Dataset manifest does not exist!"
    
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
        
    assert manifest["dataset_name"] == "EuroSAT_Sentinel2_CDVQA"
    assert manifest["modality"] == "OPTICAL_SENTINEL_2"
    assert "split_counts" in manifest
    assert manifest["split_counts"]["train"] > 0
    assert manifest["split_counts"]["val"] > 0
    assert manifest["split_counts"]["test"] > 0
    assert manifest["source"] is not None
    assert manifest["license"] is not None

def test_dataset_loading_and_preprocessing():
    tokenizer = CDVQATokenizer()
    ans_vocab = CDVQAAnswerVocab()
    tokenizer.build_vocab(["what land cover change occurred?"])
    ans_vocab.build_vocab(["no change", "transition from forest to annualcrop"])
    
    dataset = CDVQADataset(
        data_path="data/raw/cdvqa",
        split="train",
        tokenizer=tokenizer,
        ans_vocab=ans_vocab,
        is_train=True,
        synthetic=False
    )
    
    assert len(dataset) > 0
    sample = dataset[0]
    assert sample["t1"].shape == (3, 256, 256)
    assert sample["t2"].shape == (3, 256, 256)
    assert sample["question"].ndim == 1
    assert sample["answer"].ndim == 0

def test_model_initialization():
    model = LightweightCDVQA(vocab_size=50, hidden_dim=512)
    t1 = torch.randn(2, 3, 256, 256)
    t2 = torch.randn(2, 3, 256, 256)
    q = torch.randint(0, 50, (2, 5))
    lengths = torch.tensor([5, 4])
    
    out = model(t1, t2, q, lengths)
    assert out.shape == (2, 50)

def test_checkpoint_provenance_synthetic(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    train(
        data_dir="dummy",
        epochs=1,
        batch_size=2,
        lr=1e-4,
        synthetic=True,
        checkpoint_dir=str(ckpt_dir),
        seed=42
    )
    
    ckpt_file = ckpt_dir / "cdvqa_resnet18_best.pt"
    assert ckpt_file.exists()
    
    checkpoint = torch.load(ckpt_file, map_location="cpu")
    assert checkpoint["real_dataset_trained"] is False
    assert checkpoint["adaptation_status"] == "synthetic_validation"
    assert "model_name" in checkpoint
    assert "metrics" in checkpoint

def test_adapter_and_provenance_integration():
    ckpt_path = "models/checkpoints/cdvqa_resnet18_best.pt"
    if not os.path.exists(ckpt_path):
        pytest.skip("Trained checkpoint not yet generated.")
        
    adapter = ChangeVQAAdapter(checkpoint_path=ckpt_path)
    
    with open("data/raw/cdvqa/test.json", "r") as f:
        test_samples = json.load(f)
        
    sample = test_samples[0]
    res = adapter.analyze(sample["t1_path"], sample["t2_path"], sample["question"])
    
    assert "answer" in res
    assert "confidence" in res
    meta = res["metadata"]
    
    assert meta["provider"] == "local"
    assert meta["mode"] == "real"
    assert meta["is_mock"] is False
    assert meta["real_dataset_trained"] is True
    assert meta["adaptation_status"] == "remote_sensing_finetuned"
    assert meta["model"] == "LightweightCDVQA_ResNet18"
    assert meta["dataset_name"] == "EuroSAT_Sentinel2_CDVQA"

def test_specialist_registration_and_agentic_selection():
    registry = SpecialistRegistry()
    cdvqa_spec = ChangeVQASpecialist()
    gemini_spec = GeminiSpecialist()
    
    registry.register(cdvqa_spec)
    registry.register(gemini_spec)
    
    matches = registry.find_specialists(task=TaskType.CHANGE_VQA, input_count=2)
    assert len(matches) >= 1
    assert matches[0].name == "ChangeVQA"
    
    caps = cdvqa_spec.get_capabilities()
    assert caps["model"] == "LightweightCDVQA_ResNet18"
    assert caps["training_status"] == "completed"
    assert caps["adaptation_status"] == "remote_sensing_finetuned"
    assert caps["real_dataset_trained"] is True

def test_missing_checkpoint_behavior():
    adapter = ChangeVQAAdapter(checkpoint_path="non_existent_path.pt")
    with pytest.raises(RuntimeError) as excinfo:
        adapter.analyze("fake1.jpg", "fake2.jpg", "question")
    assert "ChangeVQA Model Not Configured" in str(excinfo.value)

def test_gemini_baseline_preservation():
    registry = SpecialistRegistry()
    gemini_spec = GeminiSpecialist()
    registry.register(gemini_spec)
    
    retrieved = registry.get("gemini_vlm")
    assert retrieved is not None
    assert retrieved.name == "gemini_vlm"
