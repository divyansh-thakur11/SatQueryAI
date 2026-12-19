# SatQuery AI — Phase 2A Architecture Documentation

## Overview

Phase 2A establishes the agentic remote-sensing architecture foundation for SatQuery AI. The architecture transitions the system from a single-model pipeline into an extensible, multi-specialist, and auditable geospatial intelligence system.

```mermaid
graph TD
    UserQuery[User Query + Remote-Sensing Assets] --> Ingress[API Ingress / Normalization]
    Ingress --> Bundle[InputBundle: Canonical Assets]
    Bundle --> Validator[InputValidator: Modality, File, Temporal & Co-reg Checks]
    Validator --> Planner[TaskPlanner: Joint Intent & Configuration Planning]
    Planner --> Registry[SpecialistRegistry: Model Discovery & Capability Matching]
    Registry --> Controller[AgentController: Deterministic Orchestrator]
    Controller --> SpecialistExec[Specialist Execution: Gemini VLM / Future RS Models]
    SpecialistExec --> Fusion[ResultFusion: Multi-Specialist Aggregation]
    Fusion --> Trace[Auditable ExecutionTrace: Timings, Tools, Selection Reason]
    Trace --> Response[Unified QueryResponse]
```

---

## Core Abstractions

### 1. Remote-Sensing Asset Modeling (`InputAsset`)
- Located in [`backend/models/assets.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/models/assets.py).
- Represents an individual remote-sensing image on disk.
- Core attributes:
  - `asset_id`: Unique identifier.
  - `file_path`: Path to file on disk.
  - `modality`: `Modality.OPTICAL`, `Modality.MULTISPECTRAL`, `Modality.SAR`, or `Modality.UNKNOWN`.
  - `acquisition_timestamp`: Timestamp of acquisition (`None` if unknown; never fabricated).
  - `bounds` & `crs`: Calibrated bounding coordinates (`min_lat`, `min_lon`, `max_lat`, `max_lon`) and CRS (`None` if uncalibrated; never fabricated).
  - `width`, `height`, `bands`: Extracted dimensional attributes.

### 2. Input Configuration (`InputBundle`)
- Canonical internal data structure consumed by the agent.
- API inputs (`image_id`, `image_ids`) are immediately normalized into this structure.
- Supports configurations:
  - `SINGLE`: Exactly 1 asset (e.g. optical or SAR image).
  - `BI_TEMPORAL`: Exactly 2 assets acquired at different timestamps.
  - `CROSS_MODAL`: Exactly 2 assets of complementary modalities (e.g. Optical + SAR).

### 3. Input Validation (`InputValidator`)
- Located in [`backend/services/input_validator.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/input_validator.py).
- Verifies:
  - Asset count matches the declared `InputType`.
  - Files exist, are readable, and match supported MIME types.
  - Pair compatibility:
    - Bi-temporal: verifies distinct timestamps (or emits an explicit warning); warns that spatial co-registration is assumed unless proven by metadata.
    - Cross-modal: verifies presence of complementary sensors (e.g., Optical + SAR).
- Produces a structured `ValidationResult` distinguishing hard errors from informational warnings.

### 4. Formal Task Representation (`TaskType` & `TaskPlanner`)
- Located in [`backend/models/tasks.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/models/tasks.py) and [`backend/services/query_router.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/query_router.py).
- Supported tasks:
  - `VQA`: Visual Question Answering.
  - `CAPTIONING`: Image description and overview.
  - `GROUNDING`: Spatial localization and bounding box detection.
  - `CHANGE_DETECTION`: Difference map / change segmentation.
  - `CHANGE_VQA`: Conversational reasoning over bi-temporal changes.
  - `OPTICAL_SAR_ANALYSIS`: Multi-sensor cross-modal evaluation.
  - `LAND_COVER_CLASSIFICATION`: Land cover / land use mapping.
  - `GENERAL_ANALYSIS`: Open-ended geospatial reasoning.
- `TaskPlanner` jointly evaluates **both** bundle configuration and query intent (e.g., bi-temporal + change query &rarr; `CHANGE_VQA`; bi-temporal + description query &rarr; `CAPTIONING`).

### 5. Specialist Interface & Registry (`Specialist`, `SpecialistRegistry`)
- Located in [`backend/services/specialist_base.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/specialist_base.py) and [`backend/services/specialist_registry.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/specialist_registry.py).
- Contract requirements:
  - `name`, `version`, `supported_tasks`, `supported_modalities`, `required_input_count`, `output_type`.
  - Asynchronous execution: `async execute(bundle, query, task, context) -> SpecialistOutput`.
- `SpecialistRegistry` provides dynamic lookup and filtering without hardcoded dispatch logic.

### 6. Existing Generalist (`GeminiSpecialist`)
- Located in [`backend/services/gemini_specialist.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/gemini_specialist.py).
- Wraps the existing `VisionService` and `GeminiProvider`.
- Provides generalist VLM capabilities for single-image VQA and captioning.
- Preserves 100% of Phase 1 functionality with zero breaking changes.
- Does not falsely claim dedicated land-cover classification or change detection capabilities.

### 7. Agent Controller & Result Fusion (`AgentController`, `ResultFusion`)
- Located in [`backend/services/agent_controller.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/agent_controller.py) and [`backend/services/result_fusion.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/services/result_fusion.py).
- Executes predictable, deterministic orchestration:
  1. Validate bundle via `InputValidator`.
  2. Plan task via `TaskPlanner`.
  3. Query `SpecialistRegistry` for suitable specialist.
  4. Execute specialist with per-step timing and error handling.
  5. Aggregate outputs via `ResultFusion`.
  6. Assemble auditable `ExecutionTrace`.

### 8. Auditable Execution Trace (`ExecutionTrace`)
- Located in [`backend/models/execution.py`](file:///c:/Users/Arushi/OneDrive/Desktop/SatQuery AI/backend/models/execution.py).
- Contains strictly observable execution data:
  - `task`: Target task type.
  - `input_type`: Configuration of input.
  - `selected_specialists`: List of models/tools executed.
  - `selection_reason`: Concise explanation of why the specialist was chosen.
  - `steps`: Tool name, duration in milliseconds, status, and summary.
  - `execution_status`: `"completed"`, `"failed"`, or `"partial"`.
  - `total_duration_ms`: Total execution time.
  - `warnings` and `errors`: Structured log of warnings/errors.
- Excludes internal chain-of-thought or prompt leakage.

---

## How Future Specialist Models Are Plugged In

Adding a new specialized model requires **zero changes** to the AgentController or API layer. You only need to create a `Specialist` class and register it in `SpecialistRegistry`.

### 1. Change Detection Model (e.g., Siam-Diff, ChangeFormer)
```python
from services.specialist_base import Specialist
from models.tasks import TaskType
from models.assets import Modality, InputBundle
from models.execution import SpecialistOutput

class ChangeDetectionSpecialist(Specialist):
    @property
    def name(self) -> str:
        return "change_former_v2"

    @property
    def version(self) -> str:
        return "2.1.0"

    @property
    def supported_tasks(self) -> set[TaskType]:
        return {TaskType.CHANGE_DETECTION}

    @property
    def supported_modalities(self) -> set[Modality]:
        return {Modality.OPTICAL, Modality.MULTISPECTRAL}

    @property
    def required_input_count(self) -> tuple[int, int]:
        return (2, 2)  # Exactly 2 images

    @property
    def output_type(self) -> str:
        return "mask"

    async def execute(self, bundle: InputBundle, query: str, task: TaskType, context=None) -> SpecialistOutput:
        before_img = bundle.assets[0].file_path
        after_img = bundle.assets[1].file_path
        # Run model inference ...
        return SpecialistOutput(
            answer="Change detection completed. 14.2% change detected.",
            masks=[...],
            confidence=0.92,
            model_info={"name": self.name, "version": self.version},
        )

# Register into the application registry:
registry.register(ChangeDetectionSpecialist())
```

### 2. Optical-SAR Fusion Model (e.g., Cross-Modal Attention Network)
```python
class OpticalSARSpecialist(Specialist):
    @property
    def name(self) -> str:
        return "optical_sar_fuser"

    @property
    def supported_tasks(self) -> set[TaskType]:
        return {TaskType.OPTICAL_SAR_ANALYSIS}

    @property
    def supported_modalities(self) -> set[Modality]:
        return {Modality.OPTICAL, Modality.SAR}

    @property
    def required_input_count(self) -> tuple[int, int]:
        return (2, 2)

    @property
    def output_type(self) -> str:
        return "fused"

    async def execute(self, bundle: InputBundle, query: str, task: TaskType, context=None) -> SpecialistOutput:
        # Fuse optical visible spectrum with SAR dielectric/penetration data ...
        return SpecialistOutput(...)
```

### 3. Visual Grounding Model (e.g., GeoGround, Grounding DINO on RS)
```python
class RemoteSensingGroundingSpecialist(Specialist):
    @property
    def name(self) -> str:
        return "rs_grounding_dino"

    @property
    def supported_tasks(self) -> set[TaskType]:
        return {TaskType.GROUNDING}

    @property
    def required_input_count(self) -> tuple[int, int]:
        return (1, 1)

    async def execute(self, bundle: InputBundle, query: str, task: TaskType, context=None) -> SpecialistOutput:
        # Extract bounding boxes for user queried object ...
        return SpecialistOutput(
            answer="Identified 2 aircraft bounding boxes.",
            bounding_boxes=[{"box_2d": [100, 150, 200, 250], "label": "aircraft"}],
            confidence=0.94,
        )
```

### 4. Remote-Sensing VQA Model (e.g., Earth-VQA, RS-LLaVA)
```python
class EarthVQASpecialist(Specialist):
    @property
    def name(self) -> str:
        return "rs_llava_specialist"

    @property
    def supported_tasks(self) -> set[TaskType]:
        return {TaskType.VQA, TaskType.CHANGE_VQA, TaskType.GENERAL_ANALYSIS}

    # Registered with higher priority or specific remote-sensing domain prompts
```
