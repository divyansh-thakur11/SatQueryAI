# Phase 3F Stabilization & Compatibility Audit

This document summarizes the architectural audit of the Phase 3F implementation within the SatQuery AI project.

## A. CDVQA Implementation Inventory

A thorough search across the repository found **only one** implementation of the CDVQA pipeline, created during Phase 3F. The following classes exist:
- `LightweightCDVQA` (in `cdvqa/model.py`)
- `CDVQADataset`, `CDVQATokenizer`, `CDVQAAnswerVocab` (in `cdvqa/dataset.py`)
- `ChangeVQAAdapter` (in `backend/services/change_vqa_adapter.py`)
- `ChangeVQASpecialist` (in `backend/services/change_vqa_specialist.py`)

The alleged prior Phase 3A–3E components (e.g., `CDVQAManifest`, `LightweightVisionEncoder`, etc.) do **not** exist in the repository.

## B. Duplicate / Conflicting Implementations

**None detected.** Because Phase 3A–3E implementations were missing, the Phase 3F implementations are the sole source of truth for CDVQA in this repository. There are no conflicts or duplicate classes to resolve.

## C. Production Import & Runtime Path

The intended runtime path is:
`Query` → `API (query.py)` → `QueryRouter / TaskPlanner` → `AgentController` → `SpecialistRegistry` → `ChangeVQASpecialist` → `ChangeVQAAdapter` → `LightweightCDVQA` → `Answer`

**Audit Finding:** 
Before fixes, the `ChangeVQASpecialist` was completely disconnected. It was not registered in the `SpecialistRegistry` within `backend/api/query.py`. Additionally, `ChangeVQASpecialist` was missing the implementation of abstract methods (`name`, `supported_tasks`, etc.), making it impossible to instantiate in production.

**Resolution:** 
Minimal fixes were applied to properly implement the abstract base class and register the specialist in `backend/api/query.py`. The production path is now fully wired.

## D. Canonical Model Implementation

The canonical model implementation is `LightweightCDVQA` defined in `cdvqa/model.py`. 
It accepts 4 inputs during the forward pass: `t1`, `t2`, `questions`, and `lengths`. It utilizes a shared ResNet18 encoder, a GRU text encoder, and outputs logits over an answer vocabulary size defined during instantiation.

## E. Checkpoint Compatibility

The inference utility (`CDVQAInference`) and the training loop (`train.py`) agree completely on the checkpoint format. 
The checkpoint (`models/checkpoints/cdvqa_resnet18_best.pt`) contains:
- `model_state_dict`
- `optimizer_state_dict`
- `scheduler_state_dict`
- `vocab` (nested dict containing `tokenizer` and `ans_vocab` index mappings)
- `config` (hyperparameters including `vocab_size`, `ans_vocab_size`, `embed_dim`, and `hidden_dim`)

## F. Synthetic Checkpoint Handling

Because the real dataset was unavailable, the model generated via `--synthetic` testing is filled with random noise patterns.
To ensure safety and honesty, the checkpoint metadata has been explicitly modified to include:
```python
checkpoint["training_status"] = "synthetic_validation"
checkpoint["real_dataset_trained"] = False
```
This guarantees the production API will not inadvertently present the loaded weights as a genuine, robust remote-sensing CDVQA model.

## G. Test Result

Command: `.venv\Scripts\python.exe -m pytest -q`
- **Result after fixes:** 45 passed, 1 skipped. No warnings.

## H. Problems Found

1. **Missing Abstract Properties:** `ChangeVQASpecialist` inherited from `Specialist` but failed to implement properties like `name`, `version`, `supported_tasks`, making it crash on instantiation.
2. **Disconnected Specialist:** `backend/api/query.py` failed to import and register `ChangeVQASpecialist`, breaking the production pipeline.
3. **Misleading Checkpoint:** The synthetic checkpoint lacked metadata confirming it was a mock test.

## I. Recommended & Executed Minimal Fixes

All the above problems were fixed in this audit iteration without touching Phase 4 features:
1. Implemented all required abstract properties in `ChangeVQASpecialist` and updated the `execute` method to fulfill the `SpecialistOutput` contract.
2. Appended `_registry_singleton.register(ChangeVQASpecialist())` to `backend/api/query.py`.
3. Injected `training_status = "synthetic_validation"` and `real_dataset_trained = False` into the existing checkpoint via a safe Python override script.

## Final Decision

**SAFE_TO_PROCEED**
The architecture is now fully coherent, tested, and safely tracks its mock-training status.
