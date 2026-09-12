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

def test_yuan_cdvqa_dataset_unavailable_behavior():
    """
    Validates that the pipeline correctly identifies when authentic Yuan-CDVQA
    raw imagery is missing locally and fails safely with DATASET_NOT_AVAILABLE.
    It must not silently fall back to synthetic data.
    """
    tokenizer = CDVQATokenizer()
    ans_vocab = CDVQAAnswerVocab()
    
    with pytest.raises(FileNotFoundError, match="DATASET_NOT_AVAILABLE"):
        dataset = CDVQADataset(
            data_path="data/raw/cdvqa",
            split="train",
            tokenizer=tokenizer,
            ans_vocab=ans_vocab,
            is_train=True,
            synthetic=False
        )

def test_synthetic_validation_available():
    """
    Validates that synthetic fixtures remain available for unit testing.
    """
    tokenizer = CDVQATokenizer()
    ans_vocab = CDVQAAnswerVocab()
    tokenizer.build_vocab(["what changed?"])
    ans_vocab.build_vocab(["no change"])
    
    dataset = CDVQADataset(
        data_path="data/raw/cdvqa",
        split="train",
        tokenizer=tokenizer,
        ans_vocab=ans_vocab,
        is_train=True,
        synthetic=True,
        num_synthetic_samples=10
    )
    assert len(dataset) == 10

def test_model_initialization():
    model = LightweightCDVQA(vocab_size=50, hidden_dim=512)
    t1 = torch.randn(2, 3, 256, 256)
    t2 = torch.randn(2, 3, 256, 256)
    q = torch.randint(0, 50, (2, 5))
    lengths = torch.tensor([5, 4])
    
    out = model(t1, t2, q, lengths)
    assert out.shape == (2, 50)

def test_checkpoint_provenance_synthetic(tmp_path):
    """
    Validates that training on synthetic data correctly assigns truthful
    provenance metadata (real_dataset_trained=False).
    """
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
    assert checkpoint["dataset_name"] == "synthetic_cdvqa"

def test_missing_checkpoint_behavior():
    """
    Validates adapter behavior when an authentic checkpoint is missing.
    """
    adapter = ChangeVQAAdapter(checkpoint_path="non_existent_path.pt")
    with pytest.raises(RuntimeError) as excinfo:
        adapter.analyze("fake1.jpg", "fake2.jpg", "question")
    assert "ChangeVQA Model Not Configured" in str(excinfo.value)

def test_specialist_truthful_metadata_and_routing():
    """
    Validates that the ChangeVQASpecialist reports truthful capabilities
    and routes correctly for TaskType.CHANGE_VQA.
    """
    registry = SpecialistRegistry()
    cdvqa_spec = ChangeVQASpecialist()
    
    registry.register(cdvqa_spec)
    
    matches = registry.find_specialists(task=TaskType.CHANGE_VQA, input_count=2)
    assert len(matches) >= 1
    assert matches[0].name == "ChangeVQA"
    
    caps = cdvqa_spec.get_capabilities()
    assert caps["model"] == "LightweightCDVQA_ResNet18"
    
    # Must NOT claim real_dataset_trained=True unless genuine authentic Yuan-CDVQA imagery is used
    assert caps["real_dataset_trained"] is False
    assert caps["adaptation_status"] == "synthetic_validation"
    assert caps["dataset_name"] == "Yuan-CDVQA_missing"

def test_gemini_baseline_preservation():
    """
    Validates that general VQA remains supported via Gemini.
    """
    registry = SpecialistRegistry()
    gemini_spec = GeminiSpecialist()
    registry.register(gemini_spec)
    
    retrieved = registry.get("gemini_vlm")
    assert retrieved is not None
    assert retrieved.name == "gemini_vlm"
