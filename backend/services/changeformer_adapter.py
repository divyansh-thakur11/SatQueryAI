"""
changeformer_adapter.py — ChangeFormer WSL2/local runtime adapter for SatQuery AI.

Responsibilities
----------------
- Invoke a ChangeFormerV6 inference subprocess (WSL2 or local Python) without
  importing torch/timm/einops into the SatQuery venv (Python 3.14).
- Convert Windows absolute image paths to WSL2 /mnt/<drive>/... paths.
- Pass the two temporal images through an inline inference script that replicates
  the validated ChangeFormer preprocessing pipeline exactly (no silent preprocessing
  changes — normalization and resize are handled by ChangeFormer's own CDDataset
  transform logic, reproduced faithfully in the inline script).
- Parse the subprocess output and return a structured ChangeFormerResult.
- Classify all failure modes into typed exceptions for clean specialist handling.

Runtime modes
-------------
"wsl"   — Invoke WSL2 Ubuntu Python via `wsl.exe -d <distro> -e <python> -c ...`
          This is the validated runtime (RTX 5050, CUDA 13.x, torch 2.14+cu130).
"local" — Invoke a local Python interpreter that has torch/timm/einops installed.
          This is for Linux hosts or future Windows environments where torch loads.

Path conversion
---------------
Windows paths (C:\\...) are converted to /mnt/c/... for WSL2.
The conversion is drive-letter agnostic (supports any drive, not just C:).
The user's OS username is NOT hardcoded in this file.

Preprocessing fidelity
-----------------------
The inline inference script uses the SAME normalization as ChangeFormer's CDDataset:
  mean = [0.485, 0.456, 0.406]   (ImageNet statistics used by the LEVIR pretrained model)
  std  = [0.229, 0.224, 0.225]
  Resize: both images to (img_size, img_size) with BILINEAR interpolation
  Convert: PIL RGB → torch tensor → normalize
This exactly matches the torchvision.transforms pipeline in CDDataset (is_train=False).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional

logger = logging.getLogger(__name__)


# ── Typed exceptions ──────────────────────────────────────────────────────────

class ChangeFormerError(RuntimeError):
    """Base class for all ChangeFormer adapter errors."""


class ChangeFormerRuntimeUnavailable(ChangeFormerError):
    """The configured Python runtime cannot be found or torch fails to import."""


class ChangeFormerCheckpointNotFound(ChangeFormerError):
    """The model checkpoint file does not exist at the configured path."""


class ChangeFormerDimensionError(ChangeFormerError):
    """Input images have incompatible or unsupported dimensions."""


class ChangeFormerInferenceError(ChangeFormerError):
    """The inference subprocess exited with an error or produced unparseable output."""


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class ChangeFormerResult:
    """
    Structured result from one ChangeFormerV6 inference call.

    Mask representation
    -------------------
    mask_path: PNG file where pixel value 255 = changed, 0 = unchanged.
    This is the direct argmax output of the model multiplied by 255,
    identical to what demo_LEVIR.py produces via CDEvaluator._visualize_pred().
    No thresholding, no smoothing, no post-processing beyond argmax.

    Confidence
    ----------
    confidence is explicitly None. ChangeFormerV6 does not expose calibrated
    class probabilities at its output interface (the demo pipeline only returns
    the argmax prediction). No confidence score is fabricated.
    """
    mask_path: Path               # absolute path to saved binary mask PNG
    changed_pixels: int           # number of pixels with value 255 (changed)
    total_pixels: int             # H * W of the mask
    changed_pct: float            # changed_pixels / total_pixels * 100
    model_name: str               # "ChangeFormerV6"
    checkpoint_name: str          # e.g. "best_ckpt.pt"
    checkpoint_dir: str           # checkpoint directory path (as used by the subprocess)
    img_size: int                 # resize dimension used (default 256)
    embed_dim: int                # model embed_dim (default 256)
    inference_duration_ms: float  # wall-clock time for the subprocess call
    confidence: None = None       # explicitly None — uncalibrated
    prob_map_path: Optional[Path] = None   # continuous change probability map PNG (0..255)
    mean_change_prob: Optional[float] = None
    max_change_prob: Optional[float] = None


# ── Inline inference script ───────────────────────────────────────────────────
# This script is passed as a string to the subprocess Python interpreter.
# It must be fully self-contained: no imports from the SatQuery codebase.
# It reads arguments via sys.argv and writes a JSON result to stdout.
# Preprocessing faithfully reproduces CDDataset(is_train=False) transforms.

_INFERENCE_SCRIPT = textwrap.dedent("""
import sys, os, json, traceback

def main():
    import argparse, time, numpy as np
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_dir")
    parser.add_argument("--before")
    parser.add_argument("--after")
    parser.add_argument("--checkpoint_dir")
    parser.add_argument("--checkpoint_name", default="best_ckpt.pt")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--n_class", type=int, default=2)
    parser.add_argument("--net_G", default="ChangeFormerV6")
    parser.add_argument("--output_mask")
    args = parser.parse_args()

    # ── Add ChangeFormer repo to sys.path so its modules are importable ──────
    sys.path.insert(0, args.repo_dir)

    import torch
    from PIL import Image
    import torchvision.transforms.functional as TF
    import torchvision.transforms as transforms

    # Detect device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ── Load model ───────────────────────────────────────────────────────────
    # Reconstruct the minimal args namespace that CDEvaluator / define_G expects
    import types
    model_args = types.SimpleNamespace(
        net_G=args.net_G,
        embed_dim=args.embed_dim,
        n_class=args.n_class,
        gpu_ids=["0"] if torch.cuda.is_available() else [],
        checkpoint_dir=args.checkpoint_dir,
        output_folder="/tmp/changeformer_satquery_out",
    )

    from models.networks import define_G

    net_G = define_G(args=model_args)
    ckpt_path = os.path.join(args.checkpoint_dir, args.checkpoint_name)
    if not os.path.exists(ckpt_path):
        result = {"error": f"checkpoint_not_found: {ckpt_path}"}
        print(json.dumps(result))
        return

    # weights_only=False required for PyTorch >= 2.6:
    # The LEVIR-CD checkpoint stores numpy.core.multiarray.scalar (training metadata)
    # which is not in the default allowlist. This checkpoint is from the official
    # wgcban/ChangeFormer repository and is trusted.
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    net_G.load_state_dict(checkpoint["model_G_state_dict"])
    net_G.to(device)
    net_G.eval()

    # ── Preprocessing — identical to CDDataset(is_train=False) ───────────────
    # Source: ChangeFormer/datasets/CD_dataset.py CDDataset.__getitem__
    # Resize to (img_size, img_size), convert to tensor, normalize with ImageNet stats.
    # This exactly matches the LEVIR-CD pretrained model's expected input distribution.
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    img_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    img_A = Image.open(args.before).convert("RGB")
    img_B = Image.open(args.after).convert("RGB")
    orig_w, orig_h = img_A.size  # record original size for reporting

    t_A = img_transform(img_A).unsqueeze(0).to(device)
    t_B = img_transform(img_B).unsqueeze(0).to(device)

    # ── Inference ────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_logits = net_G(t_A, t_B)[-1]          # shape: [1, 2, H, W]
        probs = torch.softmax(pred_logits, dim=1)[:, 1, :, :]  # shape: [1, H, W] values: 0..1
        pred = torch.argmax(pred_logits, dim=1)      # shape: [1, H, W]  values: 0 or 1
        pred_vis = (pred * 255).squeeze(0)           # shape: [H, W]     values: 0 or 255
        prob_vis = (probs.squeeze(0) * 255.0).clamp(0, 255)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    # ── Save mask & probability map ──────────────────────────────────────────
    mask_np = pred_vis.cpu().numpy().astype("uint8")
    prob_np = prob_vis.cpu().numpy().astype("uint8")
    prob_float = probs.squeeze(0).cpu().numpy()
    mean_change_prob = float(prob_float.mean())
    max_change_prob = float(prob_float.max())
    total_pixels = mask_np.size
    changed_pixels = int((mask_np == 255).sum())
    changed_pct = changed_pixels / total_pixels * 100.0

    os.makedirs(os.path.dirname(args.output_mask), exist_ok=True)
    mask_img = Image.fromarray(mask_np, mode="L")
    mask_img.save(args.output_mask, format="PNG")

    mask_p = Path(args.output_mask)
    prob_stem = mask_p.stem.replace("change_mask", "change_prob") if "change_mask" in mask_p.stem else f"{mask_p.stem}_prob"
    prob_path = str(mask_p.parent / f"{prob_stem}{mask_p.suffix}")
    prob_img = Image.fromarray(prob_np, mode="L")
    prob_img.save(prob_path, format="PNG")

    result = {
        "ok": True,
        "changed_pixels": changed_pixels,
        "total_pixels": total_pixels,
        "changed_pct": round(changed_pct, 4),
        "mask_path": args.output_mask,
        "prob_map_path": prob_path,
        "mean_change_prob": round(mean_change_prob, 4),
        "max_change_prob": round(max_change_prob, 4),
        "img_size": args.img_size,
        "embed_dim": args.embed_dim,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "device": str(device),
        "inference_ms": round(inference_ms, 2),
    }
    print(json.dumps(result))

try:
    main()
except Exception as exc:
    print(json.dumps({"error": f"inference_error: {exc}", "traceback": traceback.format_exc()}))
""")


# ── Path conversion utilities ─────────────────────────────────────────────────

def windows_path_to_wsl(win_path: Path) -> str:
    """
    Convert a Windows absolute path to its WSL /mnt/<drive>/... equivalent.

    Examples
    --------
    C:\\Users\\foo\\image.png  ->  /mnt/c/Users/foo/image.png
    D:\\data\\image.jpg        ->  /mnt/d/data/image.jpg

    Handles:
    - Any drive letter (lowercase in WSL)
    - Both forward and back slash separators
    - Paths already on a network share (warns, returns as-is)
    """
    try:
        pure = PureWindowsPath(win_path)
        drive = pure.drive  # e.g. "C:"
        if not drive:
            # Relative or UNC path — cannot reliably convert
            logger.warning("Cannot convert non-absolute Windows path to WSL: %s", win_path)
            return str(win_path)
        drive_letter = drive.rstrip(":").lower()
        # Build posix-style tail (strip the drive prefix from the parts)
        parts_no_drive = list(pure.parts[1:])  # skip "C:\\" element
        posix_tail = "/".join(parts_no_drive).replace("\\", "/")
        wsl_path = f"/mnt/{drive_letter}/{posix_tail}"
        return wsl_path
    except Exception as exc:
        logger.warning("Path conversion failed for '%s': %s — using as-is", win_path, exc)
        return str(win_path)


def _is_windows_path(path: Path) -> bool:
    """Return True if the path looks like a Windows absolute path (has a drive letter)."""
    try:
        return bool(PureWindowsPath(path).drive)
    except Exception:
        return False


# ── Main adapter class ────────────────────────────────────────────────────────

class ChangeFormerAdapter:
    """
    Runtime adapter that invokes ChangeFormerV6 inference as a subprocess.

    The adapter is stateless: each call to run_inference() is independent.
    Configuration is read from a Settings object on construction; this keeps
    the adapter testable without side effects.
    """

    def __init__(self, settings=None) -> None:
        if settings is None:
            from config import settings as _settings
            settings = _settings
        self._settings = settings

    # ── Public API ────────────────────────────────────────────────────────────

    def run_inference(
        self,
        before_path: Path,
        after_path: Path,
        output_mask_path: Optional[Path] = None,
    ) -> ChangeFormerResult:
        """
        Run ChangeFormerV6 change detection on a before/after image pair.

        Parameters
        ----------
        before_path : Path
            Absolute path to the 'before' image. May be a Windows path.
        after_path : Path
            Absolute path to the 'after' image. May be a Windows path.
        output_mask_path : Path, optional
            Where to save the output mask PNG. If None, a timestamped path
            inside the configured output directory is used.

        Returns
        -------
        ChangeFormerResult
            Structured result with mask path, statistics, and model info.

        Raises
        ------
        ChangeFormerRuntimeUnavailable
            When the runtime Python executable cannot be found.
        ChangeFormerCheckpointNotFound
            When the checkpoint file does not exist.
        ChangeFormerInferenceError
            When the subprocess fails or returns unparseable output.
        """
        runtime = self._settings.changeformer_runtime.lower().strip()

        if runtime == "wsl":
            return self._run_wsl(before_path, after_path, output_mask_path)
        elif runtime == "local":
            return self._run_local(before_path, after_path, output_mask_path)
        else:
            raise ChangeFormerRuntimeUnavailable(
                f"Unknown CHANGEFORMER_RUNTIME='{runtime}'. Valid values: 'wsl', 'local'."
            )

    def check_runtime(self) -> dict:
        """
        Probe the configured runtime without running inference.

        Returns a dict with keys: available (bool), runtime (str), details (str).
        Safe to call at any time — never raises.
        """
        runtime = self._settings.changeformer_runtime.lower().strip()
        try:
            if runtime == "wsl":
                return self._probe_wsl()
            elif runtime == "local":
                return self._probe_local()
            else:
                return {"available": False, "runtime": runtime,
                        "details": f"Unknown runtime '{runtime}'"}
        except Exception as exc:
            return {"available": False, "runtime": runtime, "details": str(exc)}

    # ── WSL2 runtime ──────────────────────────────────────────────────────────

    def _resolve_wsl_paths(
        self, before_path: Path, after_path: Path, output_mask_path: Optional[Path]
    ) -> tuple[str, str, str, str]:
        """
        Resolve all paths for a WSL2 call.

        Returns (before_wsl, after_wsl, mask_wsl, mask_windows)
        where mask_windows is the Windows-side path for reading the result back.
        """
        # Convert input image paths
        before_wsl = windows_path_to_wsl(before_path)
        after_wsl  = windows_path_to_wsl(after_path)

        # Determine output mask location
        if output_mask_path is None:
            ts = int(time.time() * 1000)
            mask_filename = f"change_mask_{ts}.png"
            # Write to Windows-accessible output dir so SatQuery can serve it
            win_out_dir = self._settings.changeformer_output_path
            win_out_dir.mkdir(parents=True, exist_ok=True)
            output_mask_path_win = win_out_dir / mask_filename
        else:
            output_mask_path_win = output_mask_path

        mask_wsl = windows_path_to_wsl(output_mask_path_win)
        return before_wsl, after_wsl, mask_wsl, str(output_mask_path_win)

    def _build_wsl_cmd(
        self,
        before_wsl: str,
        after_wsl: str,
        mask_wsl: str,
    ) -> list[str]:
        """Build the wsl.exe subprocess command list."""
        s = self._settings
        python_exe = s.changeformer_wsl_python
        repo_dir   = s.changeformer_wsl_repo_dir
        ckpt_dir   = s.changeformer_wsl_checkpoint_dir

        # Inline the inference script so we don't need to write a temp file to WSL
        script_args = [
            "--repo_dir",       repo_dir,
            "--before",         before_wsl,
            "--after",          after_wsl,
            "--checkpoint_dir", ckpt_dir,
            "--checkpoint_name", s.changeformer_checkpoint_name,
            "--img_size",       str(s.changeformer_img_size),
            "--embed_dim",      str(s.changeformer_embed_dim),
            "--n_class",        str(s.changeformer_n_class),
            "--net_G",          s.changeformer_net_g,
            "--output_mask",    mask_wsl,
        ]

        cmd = [
            "wsl.exe",
            "-d", s.changeformer_wsl_distro,
            "--",
            python_exe, "-c", _INFERENCE_SCRIPT,
        ] + script_args

        return cmd

    def _run_wsl(
        self,
        before_path: Path,
        after_path: Path,
        output_mask_path: Optional[Path],
    ) -> ChangeFormerResult:
        """Execute ChangeFormer inference via WSL2."""
        # ── 1. Verify wsl.exe exists ────────────────────────────────────────
        wsl_probe = self._probe_wsl()
        if not wsl_probe["available"]:
            raise ChangeFormerRuntimeUnavailable(wsl_probe["details"])

        before_wsl, after_wsl, mask_wsl, mask_win = self._resolve_wsl_paths(
            before_path, after_path, output_mask_path
        )

        cmd = self._build_wsl_cmd(before_wsl, after_wsl, mask_wsl)

        logger.info(
            "ChangeFormer WSL inference: before=%s after=%s mask=%s",
            before_wsl, after_wsl, mask_wsl,
        )

        # ── 2. Execute subprocess ────────────────────────────────────────────
        wall_start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,  # 5-minute hard cap
            )
        except FileNotFoundError:
            raise ChangeFormerRuntimeUnavailable(
                "wsl.exe not found. WSL2 is required for the ChangeFormer runtime."
            )
        except subprocess.TimeoutExpired:
            raise ChangeFormerInferenceError("ChangeFormer inference timed out after 300 s.")
        wall_ms = (time.perf_counter() - wall_start) * 1000.0

        # ── 3. Parse result ──────────────────────────────────────────────────
        return self._parse_subprocess_result(
            proc=proc,
            mask_win_path=Path(mask_win),
            wall_ms=wall_ms,
        )

    def _probe_wsl(self) -> dict:
        """Check whether wsl.exe is reachable and the configured python exists."""
        try:
            check = subprocess.run(
                ["wsl.exe", "--version"],
                capture_output=True, text=True, timeout=10
            )
            # wsl --version exits 0 on modern WSL2
            if check.returncode not in (0, 1):
                return {"available": False, "runtime": "wsl",
                        "details": f"wsl.exe returned code {check.returncode}"}
        except FileNotFoundError:
            return {"available": False, "runtime": "wsl",
                    "details": "wsl.exe not found on PATH (WSL2 not installed or not accessible)."}
        except Exception as exc:
            return {"available": False, "runtime": "wsl", "details": str(exc)}

        # Check that the WSL Python exists
        s = self._settings
        py_check = subprocess.run(
            ["wsl.exe", "-d", s.changeformer_wsl_distro, "--", s.changeformer_wsl_python, "--version"],
            capture_output=True, text=True, timeout=15
        )
        if py_check.returncode != 0:
            return {
                "available": False,
                "runtime": "wsl",
                "details": (
                    f"WSL Python not found at '{s.changeformer_wsl_python}' "
                    f"in distro '{s.changeformer_wsl_distro}'. "
                    f"stderr: {py_check.stderr.strip()}"
                ),
            }

        return {
            "available": True,
            "runtime": "wsl",
            "details": py_check.stdout.strip() or py_check.stderr.strip(),
        }

    # ── Local runtime ─────────────────────────────────────────────────────────

    def _run_local(
        self,
        before_path: Path,
        after_path: Path,
        output_mask_path: Optional[Path],
    ) -> ChangeFormerResult:
        """Execute ChangeFormer inference using a local Python interpreter."""
        s = self._settings
        python_exe = s.changeformer_local_python
        if not python_exe or not Path(python_exe).is_file():
            raise ChangeFormerRuntimeUnavailable(
                f"CHANGEFORMER_LOCAL_PYTHON='{python_exe}' is not set or does not exist."
            )

        repo_dir  = s.changeformer_local_repo_dir
        ckpt_dir  = s.changeformer_local_checkpoint_dir

        if output_mask_path is None:
            ts = int(time.time() * 1000)
            output_mask_path = self._settings.changeformer_output_path / f"change_mask_{ts}.png"

        script_args = [
            "--repo_dir",       repo_dir,
            "--before",         str(before_path),
            "--after",          str(after_path),
            "--checkpoint_dir", ckpt_dir,
            "--checkpoint_name", s.changeformer_checkpoint_name,
            "--img_size",       str(s.changeformer_img_size),
            "--embed_dim",      str(s.changeformer_embed_dim),
            "--n_class",        str(s.changeformer_n_class),
            "--net_G",          s.changeformer_net_g,
            "--output_mask",    str(output_mask_path),
        ]

        cmd = [python_exe, "-c", _INFERENCE_SCRIPT] + script_args

        logger.info("ChangeFormer local inference: before=%s after=%s", before_path, after_path)

        wall_start = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except FileNotFoundError:
            raise ChangeFormerRuntimeUnavailable(
                f"Local Python interpreter not found: '{python_exe}'"
            )
        except subprocess.TimeoutExpired:
            raise ChangeFormerInferenceError("ChangeFormer local inference timed out after 300 s.")
        wall_ms = (time.perf_counter() - wall_start) * 1000.0

        return self._parse_subprocess_result(proc=proc, mask_win_path=output_mask_path, wall_ms=wall_ms)

    def _probe_local(self) -> dict:
        """Check whether the configured local Python interpreter is usable."""
        s = self._settings
        python_exe = s.changeformer_local_python
        if not python_exe:
            return {"available": False, "runtime": "local",
                    "details": "CHANGEFORMER_LOCAL_PYTHON is not configured."}
        try:
            check = subprocess.run(
                [python_exe, "--version"], capture_output=True, text=True, timeout=10
            )
            if check.returncode == 0:
                return {"available": True, "runtime": "local",
                        "details": check.stdout.strip() or check.stderr.strip()}
            return {"available": False, "runtime": "local",
                    "details": f"Python exited with code {check.returncode}: {check.stderr.strip()}"}
        except FileNotFoundError:
            return {"available": False, "runtime": "local",
                    "details": f"Python not found: '{python_exe}'"}
        except Exception as exc:
            return {"available": False, "runtime": "local", "details": str(exc)}

    # ── Result parsing ────────────────────────────────────────────────────────

    def _parse_subprocess_result(
        self,
        proc: subprocess.CompletedProcess,
        mask_win_path: Path,
        wall_ms: float,
    ) -> ChangeFormerResult:
        """
        Parse the subprocess stdout JSON and build a ChangeFormerResult.

        The inference script always writes exactly one JSON line to stdout.
        stderr is captured for error logging but never exposed to the user directly.
        """
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()

        if stderr:
            logger.debug("ChangeFormer subprocess stderr:\n%s", stderr)

        # Try to find the JSON line in stdout (last line wins — avoids torch startup noise)
        json_line: Optional[str] = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                json_line = line
                break

        if not json_line:
            logger.error("ChangeFormer subprocess stdout:\n%s", stdout)
            logger.error("ChangeFormer subprocess stderr:\n%s", stderr)
            raise ChangeFormerInferenceError(
                f"Subprocess produced no JSON output. "
                f"Return code: {proc.returncode}. "
                f"stderr snippet: {stderr[:500] if stderr else '(empty)'}"
            )

        try:
            data = json.loads(json_line)
        except json.JSONDecodeError as exc:
            raise ChangeFormerInferenceError(
                f"Could not parse subprocess JSON output: {exc}. Output: {json_line[:300]}"
            ) from exc

        # Check for structured errors from the inference script
        if "error" in data:
            err_msg = data["error"]
            tb = data.get("traceback", "")
            if "checkpoint_not_found" in err_msg:
                raise ChangeFormerCheckpointNotFound(err_msg)
            raise ChangeFormerInferenceError(
                f"Inference script error: {err_msg}"
                + (f"\n{tb}" if tb else "")
            )

        if not data.get("ok"):
            raise ChangeFormerInferenceError(f"Inference script returned unexpected result: {data}")

        s = self._settings
        prob_map_raw = data.get("prob_map_path")
        prob_map_path = Path(prob_map_raw) if prob_map_raw else None
        return ChangeFormerResult(
            mask_path=mask_win_path,
            changed_pixels=int(data["changed_pixels"]),
            total_pixels=int(data["total_pixels"]),
            changed_pct=float(data["changed_pct"]),
            model_name=s.changeformer_net_g,
            checkpoint_name=s.changeformer_checkpoint_name,
            checkpoint_dir=(
                s.changeformer_wsl_checkpoint_dir
                if s.changeformer_runtime == "wsl"
                else s.changeformer_local_checkpoint_dir
            ),
            img_size=int(data.get("img_size", s.changeformer_img_size)),
            embed_dim=int(data.get("embed_dim", s.changeformer_embed_dim)),
            inference_duration_ms=float(data.get("inference_ms", wall_ms)),
            confidence=None,
            prob_map_path=prob_map_path,
            mean_change_prob=float(data["mean_change_prob"]) if data.get("mean_change_prob") is not None else None,
            max_change_prob=float(data["max_change_prob"]) if data.get("max_change_prob") is not None else None,
        )
