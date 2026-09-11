import os
import torch
import pytest
import shutil
from cdvqa.dataset import CDVQATokenizer, CDVQAAnswerVocab, CDVQADataset
from cdvqa.train import train
from backend.services.change_vqa_adapter import ChangeVQAAdapter
from cdvqa.inference import ModelNotConfiguredError

def test_vocabulary_isolation():
    tokenizer = CDVQATokenizer()
    # Build vocabulary purely on training dummy data
    tokenizer.build_vocab(["this is a train question"])
    
    assert tokenizer.vocab_size == 7 # PAD, UNK, this, is, a, train, question
    
    # Test encoding a validation question with unseen words
    val_q = "this is a validation question"
    tokens = tokenizer.encode(val_q)
    
    # "validation" is unknown -> index 1
    assert 1 in tokens
    assert len(tokens) == 5

def test_synthetic_training_pipeline(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    
    # Run a tiny synthetic training loop
    train(
        data_dir="dummy",
        epochs=1,
        batch_size=2,
        lr=1e-4,
        synthetic=True,
        checkpoint_dir=str(checkpoint_dir),
        seed=42
    )
    
    best_model_path = checkpoint_dir / "cdvqa_resnet18_best.pt"
    assert best_model_path.exists()
    
    # Check what is inside
    checkpoint = torch.load(best_model_path, map_location="cpu")
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "vocab" in checkpoint
    assert "config" in checkpoint

def test_adapter_missing_checkpoint():
    adapter = ChangeVQAAdapter(checkpoint_path="non_existent.pt")
    
    with pytest.raises(RuntimeError) as excinfo:
        adapter.analyze("fake1.jpg", "fake2.jpg", "what changed?")
    
    assert "ChangeVQA Model Not Configured" in str(excinfo.value)
