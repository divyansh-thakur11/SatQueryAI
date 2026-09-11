# Phase 3F: CDVQA Training Infrastructure

This document outlines the training infrastructure for the Lightweight CDVQA model.

## Status Summary

* **IMPLEMENTED**: Complete training loop (`cdvqa/train.py`), PyTorch Dataset (`cdvqa/dataset.py`), Lightweight model architecture (`cdvqa/model.py`), evaluation logic (`cdvqa/evaluate.py`), and inference/adapter utilities.
* **TRAINED**: Synthetic data only. Real training was NOT RUN because the dataset is unavailable.
* **EVALUATED**: Synthetic data only. Real evaluation was NOT RUN.
* **DATASET NOT AVAILABLE**: The `data/raw/cdvqa/` dataset and associated splits were missing from the repository.
* **CHECKPOINT NOT AVAILABLE**: No real checkpoint exists. A synthetic checkpoint is generated for testing adapter behavior.

## Dataset & Vocabulary

The dataset is expected to be located in `data/raw/cdvqa/` with `train.json`, `val.json`, and `test.json` files containing image pair paths, questions, and answers. 
- **Vocabulary Construction**: The training script (`cdvqa.train`) strictly loads the `train.json` file to construct the vocabulary and answer indices. No validation or test data is leaked into the tokenizer.

## Model Architecture

The Lightweight CDVQA model uses a shared ResNet18 visual encoder (excluding the final FC layer) projecting to a hidden dimension (512). The two temporal feature maps ($v_1, v_2$) are used to compute difference ($v_2 - v_1$) and absolute difference ($|v_2 - v_1|$). These 4 vectors, along with a GRU-encoded question vector, are concatenated and passed through an MLP classification head to produce an answer index.

## Hardware Requirements

- **GPU**: CUDA execution is supported and automatically utilized if available.
- **CPU**: Fallback supported (and used during synthetic validation due to environment constraints).

## Training Configuration

The script uses configurable hyperparameters:
- **Optimizer**: AdamW
- **Learning Rate**: 1e-4
- **Weight Decay**: 1e-4
- **Scheduler**: CosineAnnealingLR
- **Loss**: CrossEntropyLoss
- **Default Epochs**: 5
- **Default Batch Size**: 16

## Checkpointing

Checkpoints are saved to `models/checkpoints/cdvqa_resnet18_best.pt` only if a new best validation accuracy is achieved. The checkpoint includes the model `state_dict`, optimizer and scheduler states, the tokenizer mapping, and model hyperparameters to ensure perfectly reproducible inference without requiring external configuration files.

## Evaluation Metrics

Evaluation computes:
1. Overall Accuracy
2. Exact-Match Accuracy
3. Per-Question-Type Accuracy
4. Number of Evaluated Samples
5. Unknown/OOV Predictions

Results are designed to be outputted to `reports/cdvqa_test_results.json`.

## Inference & Adapter

The `CDVQAInference` class loads the checkpoint independently and runs standard `torch.no_grad()` evaluation. 
The production `ChangeVQASpecialist` cleanly integrates this adapter. If a checkpoint is missing, it raises a clear `ModelNotConfiguredError` rather than fabricating LLM text.

## Limitations

Since the original Phase 3A-3E components and the dataset were completely absent from the local repository, this pipeline relies on a re-implementation of the architectural constraints provided in the specification and was verified entirely on synthetic noise data. Real metric extraction is impossible without the actual training data.
