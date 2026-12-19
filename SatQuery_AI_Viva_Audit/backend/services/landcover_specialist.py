"""
landcover_specialist.py — Remote-Sensing Specialist for Land Cover and Scene Classification.

Integrates the authentic EuroSAT-adapted ResNet18 model into the SatQuery AI
agent architecture. Performs deterministic preprocessing (RGB, 64x64 resize,
ImageNet normalization) and real PyTorch inference.

Strict Constraints:
- Softmax output is labeled as "prediction_probability", NEVER "calibrated confidence".
- Overall output confidence remains None (UNCALIBRATED).
- Model weights are loaded once and reused across queries.
- Strict provenance preservation: provenance_status = "AUTHENTIC_DATA_TRAINED".
- Out-of-domain safety: Incompatible modalities (e.g. SAR) or corrupt inputs return
  execution_status = "degraded" without fabricating predictions or confidence.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

from models.assets import InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from services.specialist_base import Specialist

logger = logging.getLogger(__name__)

# Repository root and robust checkpoint resolution
try:
    from config import PROJECT_ROOT
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_CHECKPOINT_REL_PATH = Path("models/checkpoints/satquery_rs_resnet18_eurosat.pt")
DEFAULT_CHECKPOINT_PATH = (PROJECT_ROOT / DEFAULT_CHECKPOINT_REL_PATH).resolve()


def resolve_checkpoint_path(path: Optional[Union[str, Path]] = None) -> Path:
    """
    Resolve checkpoint path relative to repository root regardless of execution CWD.
    Handles None (uses default), absolute Path, or relative Path/str.
    """
    if path is None:
        return DEFAULT_CHECKPOINT_PATH

    raw = Path(path)
    if raw.is_absolute():
        return raw.resolve()

    # Check relative to PROJECT_ROOT first
    root_resolved = (PROJECT_ROOT / raw).resolve()
    if root_resolved.exists():
        return root_resolved

    # Check relative to current working directory
    cwd_resolved = raw.resolve()
    if cwd_resolved.exists():
        return cwd_resolved

    # Fall back to PROJECT_ROOT path for clear diagnostics on failure
    return root_resolved


# EuroSAT 10 classes
EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


class LandCoverSpecialist(Specialist):
    """
    Dedicated remote-sensing specialist for land cover and scene classification.
    Powered by an authentic EuroSAT-adapted ResNet18 checkpoint.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self._name = "landcover_specialist"
        self._version = "1.0-eurosat"
        self._checkpoint_path = resolve_checkpoint_path(checkpoint_path)
        self._device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Lazy model loading: loaded once on first access or explicitly via load_model()
        self._model: Optional[nn.Module] = None
        self._classes: List[str] = EUROSAT_CLASSES
        self._ckpt_meta: Dict[str, Any] = {}
        self._is_loaded: bool = False

        # Deterministic transform matching Stage 1 EuroSAT adaptation
        self._transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return {TaskType.LAND_COVER_CLASSIFICATION}

    @property
    def supported_modalities(self) -> Set[Modality]:
        # Optical imagery only (multispectral supported via RGB extraction).
        # SAR is explicitly NOT supported by this optical classifier.
        return {Modality.OPTICAL, Modality.MULTISPECTRAL}

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return (1, 1)

    @property
    def output_type(self) -> str:
        return "classification"

    def _ensure_model_loaded(self) -> None:
        """Load checkpoint once and cache the model."""
        if self._is_loaded and self._model is not None:
            return

        if not self._checkpoint_path.exists():
            raise FileNotFoundError(
                f"EuroSAT model checkpoint not found at {self._checkpoint_path}. "
                "Ensure Stage 1 adaptation has completed."
            )

        logger.info("Loading adapted EuroSAT RS model from %s...", self._checkpoint_path)
        ckpt = torch.load(self._checkpoint_path, map_location=self._device, weights_only=False)

        # Integrity & provenance checks
        provenance = ckpt.get("provenance_status")
        if provenance != "AUTHENTIC_DATA_TRAINED":
            raise ValueError(
                f"INTEGRITY ERROR: Checkpoint {self._checkpoint_path} provenance status is "
                f"'{provenance}', not 'AUTHENTIC_DATA_TRAINED'."
            )
        if ckpt.get("is_synthetic", True) is not False:
            raise ValueError("INTEGRITY ERROR: Synthetic checkpoint rejected.")

        self._classes = ckpt.get("classes", EUROSAT_CLASSES)
        num_classes = len(self._classes)

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self._device)
        model.eval()

        self._model = model
        self._ckpt_meta = {
            "model_name": "satquery_rs_resnet18_eurosat",
            "architecture": "ResNet18",
            "dataset_name": ckpt.get("dataset_name", "EuroSAT Sentinel-2"),
            "provenance_status": provenance,
            "val_accuracy": ckpt.get("val_accuracy"),
            "macro_f1": ckpt.get("macro_f1"),
            "epoch": ckpt.get("epoch"),
            "checkpoint_sha256": ckpt.get("checkpoint_sha256"),
        }
        self._is_loaded = True
        logger.info(
            "EuroSAT RS model loaded successfully (10 classes, val_acc=%.2f%%, macro_f1=%.4f).",
            (ckpt.get("val_accuracy") or 0.0) * 100.0,
            ckpt.get("macro_f1") or 0.0,
        )

    def _load_and_preprocess_image(self, image_path: Path) -> Tuple[Optional[torch.Tensor], Optional[str]]:
        """
        Load image from disk and preprocess to 64x64 RGB tensor.
        Handles standard formats (JPEG, PNG) and GeoTIFF.
        Returns (tensor, error_message).
        """
        try:
            # Check GeoTIFF via rasterio if available
            ext = image_path.suffix.lower()
            if ext in {".tif", ".tiff"}:
                try:
                    import rasterio
                    with rasterio.open(image_path) as src:
                        count = src.count
                        if count >= 3:
                            # Read first 3 bands as RGB
                            r = src.read(1)
                            g = src.read(2)
                            b = src.read(3)
                            rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
                            # Normalize to 0-255 uint8 if needed
                            if rgb.max() > 255.0:
                                rgb = (rgb / rgb.max() * 255.0).clip(0, 255)
                            pil_img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
                        elif count == 1:
                            gray = src.read(1).astype(np.float32)
                            if gray.max() > 255.0:
                                gray = (gray / gray.max() * 255.0).clip(0, 255)
                            pil_img = Image.fromarray(gray.astype(np.uint8), mode="L").convert("RGB")
                        else:
                            pil_img = Image.open(image_path).convert("RGB")
                except Exception:
                    pil_img = Image.open(image_path).convert("RGB")
            else:
                pil_img = Image.open(image_path).convert("RGB")

            # Validate dimensions
            if pil_img.width <= 0 or pil_img.height <= 0:
                return None, "Degenerate image dimensions."

            tensor = self._transform(pil_img).unsqueeze(0).to(self._device)
            return tensor, None

        except Exception as exc:
            return None, f"Failed to load or preprocess image: {exc}"

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        """
        Execute land cover classification on the provided bundle.
        """
        if not bundle.assets:
            return SpecialistOutput(
                answer="No assets provided in input bundle.",
                confidence=None,
                metadata={"execution_status": "failed"},
                model_info={"name": self.name, "execution_status": "failed"},
            )

        asset = bundle.primary_asset

        # Out-of-domain safety check: SAR modality rejection
        if asset.modality == Modality.SAR:
            logger.warning("LandCoverSpecialist rejecting SAR asset (modality incompatibility).")
            return SpecialistOutput(
                answer=(
                    "EuroSAT Land Cover Specialist was not executed on SAR imagery. "
                    "The model was adapted exclusively on optical Sentinel-2 imagery and does "
                    "not support synthetic aperture radar data."
                ),
                confidence=None,
                classifications=[],
                spatial_evidence={
                    "task": task.value,
                    "model": "satquery_rs_resnet18_eurosat",
                    "provenance_status": "AUTHENTIC_DATA_TRAINED",
                    "execution_status": "degraded",
                    "reason": "SAR modality is incompatible with the optical EuroSAT classifier.",
                },
                metadata={
                    "task": task.value,
                    "execution_status": "degraded",
                    "modality": asset.modality.value,
                    "provenance_status": "AUTHENTIC_DATA_TRAINED",
                },
                model_info={
                    "name": self.name,
                    "model": "satquery_rs_resnet18_eurosat",
                    "version": self.version,
                    "execution_status": "degraded",
                    "provenance_status": "AUTHENTIC_DATA_TRAINED",
                },
            )

        # Ensure model is ready
        try:
            self._ensure_model_loaded()
        except Exception as exc:
            logger.error("Failed to load EuroSAT model: %s", exc)
            return SpecialistOutput(
                answer=f"EuroSAT model loading error: {exc}",
                confidence=None,
                metadata={"execution_status": "failed", "error": str(exc)},
                model_info={"name": self.name, "execution_status": "failed"},
            )

        # Preprocessing with input validation
        tensor, error_msg = self._load_and_preprocess_image(asset.file_path)
        if error_msg or tensor is None:
            logger.warning("Image preprocessing failed: %s", error_msg)
            return SpecialistOutput(
                answer=f"Land cover analysis degraded: {error_msg}",
                confidence=None,
                classifications=[],
                spatial_evidence={
                    "task": task.value,
                    "execution_status": "degraded",
                    "reason": error_msg,
                    "provenance_status": "AUTHENTIC_DATA_TRAINED",
                },
                metadata={"execution_status": "degraded"},
                model_info={
                    "name": self.name,
                    "execution_status": "degraded",
                    "provenance_status": "AUTHENTIC_DATA_TRAINED",
                },
            )

        # Real PyTorch forward inference
        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        sorted_indices = np.argsort(probs)[::-1]

        top_predictions = [
            {
                "class": self._classes[idx],
                "prediction_probability": round(float(probs[idx]), 4),
            }
            for idx in sorted_indices
        ]

        top_class = top_predictions[0]["class"]
        top_prob = top_predictions[0]["prediction_probability"]

        visual_evidence = {
            "evidence_type": "scene_classification_probabilities",
            "predicted_class": top_class,
            "prediction_probability": top_prob,
            "top_predictions": top_predictions[:5],
            "source_model": "satquery_rs_resnet18_eurosat",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "dataset": "EuroSAT Sentinel-2 Satellite Dataset",
            "spatial_localization": "UNAVAILABLE",
            "spatial_localization_note": (
                "Patch-level scene classification evidence only; dense pixel segmentation or bounding boxes "
                "are not produced by this model architecture."
            ),
        }

        # Structured evidence payload
        evidence = {
            "task": task.value,
            "model": "satquery_rs_resnet18_eurosat",
            "dataset": "EuroSAT Sentinel-2",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "predicted_class": top_class,
            "prediction_probability": top_prob,
            "top_predictions": top_predictions[:5],
            "execution_status": "completed",
            "architecture": "ResNet18",
            "classes_evaluated": len(self._classes),
            "visual_evidence": visual_evidence,
        }

        metadata = {
            "task": task.value,
            "model": "satquery_rs_resnet18_eurosat",
            "dataset": "EuroSAT Sentinel-2",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "predicted_class": top_class,
            "prediction_probability": top_prob,
            "top_predictions": top_predictions[:5],
            "execution_status": "completed",
            "visual_evidence": visual_evidence,
        }

        model_info = {
            "name": self.name,
            "model": "satquery_rs_resnet18_eurosat",
            "version": self.version,
            "dataset": "EuroSAT Sentinel-2",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "architecture": "ResNet18",
            "val_accuracy": self._ckpt_meta.get("val_accuracy"),
            "macro_f1": self._ckpt_meta.get("macro_f1"),
            "execution_status": "completed",
        }

        runner_up = top_predictions[1] if len(top_predictions) > 1 else None
        third_pred = top_predictions[2] if len(top_predictions) > 2 else None
        margin = round(top_prob - runner_up["prediction_probability"], 4) if runner_up else top_prob

        top3_summary = ", ".join(
            f"{p['class']} ({p['prediction_probability']:.2%})"
            for p in top_predictions[:3]
        )

        class_descriptions = {
            "AnnualCrop": "seasonal agricultural cropland characterized by regular parcel geometry and bare-soil/crop cycles",
            "Forest": "dense arboreal canopy cover with low visible impervious surface",
            "HerbaceousVegetation": "natural grassland, shrubland, or non-woody vegetated terrain",
            "Highway": "major linear transport corridor and surrounding road infrastructure",
            "Industrial": "large-footprint commercial or industrial structures with high-albedo roofs and impervious yards",
            "Pasture": "managed grazing grassland with homogeneous herbaceous reflectance",
            "PermanentCrop": "perennial agricultural cultivation such as orchards, vineyards, or plantations",
            "Residential": "dense urban/suburban residential fabric with road networks and building rooftops",
            "River": "linear hydrological channel or riverine waterway",
            "SeaLake": "open standing water body (lake, reservoir, or coastal marine surface) with low optical reflectance",
        }
        cls_desc = class_descriptions.get(top_class, "remote-sensing land-cover class")

        answer_text = (
            f"Land-Cover Classification: {top_class} "
            f"(RS Model Probability: {top_prob:.2%}).\n\n"
            f"Explanation & Model Evidence:\n"
            f"- Dominant Class Interpretation: The EuroSAT-adapted ResNet18 specialist identified '{top_class}' "
            f"({cls_desc}) as the highest-probability land-cover category.\n"
            f"- Top-3 Class Distribution: {top3_summary} (margin over runner-up: +{margin:.2%}).\n"
            f"- Provenance & Scope: Computed via local PyTorch inference on 'satquery_rs_resnet18_eurosat.pt' "
            f"(64×64 RGB patch-level classification across 10 Sentinel-2 classes; softmax probabilities are uncalibrated)."
        )

        permitted_params = {
            "input_resolution": "64x64",
            "top_k": 5,
            "bands_used": "RGB (3-channel)",
            "normalization": "ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])",
        }
        evidence["probability_margin"] = margin
        evidence["permitted_parameters"] = permitted_params
        metadata["probability_margin"] = margin
        metadata["permitted_parameters"] = permitted_params
        model_info["permitted_parameters"] = permitted_params

        return SpecialistOutput(
            answer=answer_text,
            confidence=None,  # Strictly UNCALIBRATED. Softmax is prediction_probability only.
            detections=[],
            masks=[],
            bounding_boxes=[],
            classifications=top_predictions[:5],
            spatial_evidence=evidence,
            metadata=metadata,
            model_info=model_info,
        )
