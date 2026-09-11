# Phase 5: Single-Image Remote-Sensing VQA

This document details the Single-Image VQA specialist boundary implemented for SatQuery AI. 

> [!IMPORTANT]
> The exact model checkpoint for real single-image remote sensing VQA is **NOT CONFIGURED** locally. To comply with strict integrity policies, this module explicitly defines the architecture boundary, error states, and a mock mode, rather than fabricating a real inference checkpoint.

## A. Purpose
To handle visual question answering tasks specifically for single-image inputs (optical or multispectral). This ensures that single-image VQA queries do not incorrectly trigger change detection pathways or multi-modal analysis pathways.

## B. Input Contract
- Exactly **one** image asset (TIFF, GeoTIFF, PNG, JPEG).
- **One** natural language question (e.g. "What is visible here?", "Are there buildings?").
- Routed as `TaskType.VQA` or `TaskType.GENERAL_ANALYSIS`.

## C. Output Contract
A `SpecialistOutput` object containing:
- `answer`: Textual answer.
- `confidence`: Float [0, 1] (or None if unavailable/not configured).
- `metadata`: Contains a strict `provenance` dictionary defining the model source and execution state.

## D. Model Architecture
- **Adapter Layer**: `SingleImageVQAAdapter` acts as the boundary.
- **Specialist Logic**: `SingleImageVQASpecialist` handles exactly 1 input constraint, executing inference, and standardizing the output structure.

## E. Model/Checkpoint Provenance
Because a real VQA checkpoint is not provided:
- Model Name: `RS-VQA-Baseline`
- Checkpoint Path: `None`
- Status: `MODEL_NOT_CONFIGURED` or `MOCK_MODEL`

## F. Remote-Sensing Adaptation Status
- **Actual adaptation is NOT demonstrated in Phase 5** due to the lack of a real checkpoint. 
- The codebase explicitly sets `adapted_for_remote_sensing=False` in the provenance metadata until a real adapted checkpoint is provided.

## G. Hardware Requirements
- Designed to eventually target an 8GB RTX 5050 Laptop GPU.

## H. Routing Behavior
- Updated `QueryRouter` to prevent adversarial single-image inputs (e.g., passing 1 image and asking "what changed?") from invoking `CHANGE_VQA`. 
- Such queries safely fall back to general `VQA` for the single image.

## I. Error Handling
- **Missing Checkpoint**: Fast-fails and sets status to `MODEL_NOT_CONFIGURED`.
- **Multiple Images**: Fast-fails via ValueError ("exactly 1 image").
- **Empty Question**: Fast-fails via ValueError.
- **Corrupted Input**: Defer to Phase 4 `InputValidator` checks or `INFERENCE_ERROR`.

## J. Confidence Policy
- If mock, mock confidence is returned.
- If unavailable/not configured, confidence is strictly `None` (not fabricated).

## K. Mock Mode
- Configurable via `USE_MOCK_SINGLE_IMAGE_VQA` environment variable or adapter parameter.
- Provides static deterministic answers for GUI development and testing without claiming real VQA performance.

## L. Test Coverage
Comprehensive coverage in `tests/test_single_image_vqa.py` verifying:
- Initialization limits.
- Missing model execution (MODEL_NOT_CONFIGURED).
- Mock execution (SUCCESS, static answers).
- Multiple image rejection.
- Adversarial routing interception.

## M. Known Limitations
- Without a real model, this system relies entirely on mock responses.
- The pipeline does not currently generate spatial grounding masks for single-image VQA. Grounding will be explicitly handled in Phase 6.
