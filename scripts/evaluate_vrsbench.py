"""
scripts/evaluate_vrsbench.py — Entry point for VRSBench Evaluation (Phase 5-B / P5-B).

Supports:
- Protocol selection: --protocol pilot (200 samples) | --protocol scaled (1,000 samples)
- Deterministic manifest sampling with fixed seed 42
- Real inference adapter execution via VRSBenchInferenceAdapter
- Explicit failure reporting if no inference adapter is supplied
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.vrsbench_evaluator import VRSBenchEvaluator
from eval.vrsbench_sampler import create_deterministic_manifest, PROTOCOLS


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:
        return "UNKNOWN"


def get_package_versions() -> dict:
    packages = ["numpy", "pycocoevalcap", "pytest", "torch"]
    versions = {}
    for pkg in packages:
        try:
            import importlib.metadata
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "NOT_INSTALLED"
    return versions


def main():
    parser = argparse.ArgumentParser(description="VRSBench Evaluation Entry Point")
    parser.add_argument("--protocol", choices=["pilot", "scaled"], default="pilot",
                        help="Evaluation protocol: 'pilot' (200 samples) or 'scaled' (1,000 samples).")
    parser.add_argument("--dataset-dir", type=str, default="data/benchmarks/vrsbench",
                        help="Path to the VRSBench dataset root directory.")
    parser.add_argument("--output-dir", type=str, default="data/outputs",
                        help="Directory to save the evaluation report.")
    parser.add_argument("--use-adapter", action="store_true",
                        help="Instantiate real VRSBenchInferenceAdapter for genuine agent inference.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for deterministic sample selection.")
    parser.add_argument("--enable-llm-fallback", action="store_true",
                        help="Enable OpenAI LLM fallback for semantic equivalence checking in VQA.")
    parser.add_argument("--llm-model", type=str, default="gpt-4o-mini",
                        help="OpenAI-compatible model name to use for the fallback.")

    args = parser.parse_args()

    dataset_path = Path(args.dataset_dir)
    if not dataset_path.exists():
        print(f"Error: Dataset directory {dataset_path} does not exist.")
        sys.exit(1)

    prov_path = dataset_path / "provenance.json"
    if not prov_path.exists():
        print(f"Error: Provenance file {prov_path} does not exist. Run data provisioning first.")
        sys.exit(1)

    with open(prov_path, "r", encoding="utf-8") as f:
        prov_data = json.load(f)

    # 1. Generate or load deterministic sample manifest
    print(f"Generating deterministic sample manifest (Protocol: {args.protocol}, Seed: {args.seed})...")
    manifest = create_deterministic_manifest(
        dataset_dir=dataset_path,
        protocol=args.protocol,
        seed=args.seed,
    )
    protocol_label = manifest.get("protocol_label", PROTOCOLS[args.protocol]["label"])
    print(f"Manifest ready: {manifest['total_samples']} samples selected.")

    # 2. Setup Inference Adapter or declare absence
    model = None
    if args.use_adapter:
        print("Connecting real VRSBenchInferenceAdapter to AgentController pipeline...")
        from eval.vrsbench_adapter import VRSBenchInferenceAdapter
        model = VRSBenchInferenceAdapter(images_dir=dataset_path / "Images_val")
    else:
        print("\nNotice: --use-adapter not passed.")
        print("Per P5-B protocol, evaluation requires a real model inference adapter.")
        print("Evaluator will report status: MODEL_INFERENCE_ADAPTER_REQUIRED and emit null numerical metrics.")

    evaluator = VRSBenchEvaluator(
        dataset_dir=dataset_path,
        enable_llm_fallback=args.enable_llm_fallback,
        llm_model=args.llm_model,
    )

    print(f"\nExecuting VRSBench Evaluation ({protocol_label})...")
    result = evaluator.evaluate(
        model=model,
        subset_samples=manifest.get("samples"),
        protocol_label=protocol_label,
    )

    timestamp = int(time.time())
    iso_time = datetime.now(timezone.utc).isoformat()

    output_path = Path(args.output_dir) / f"vrsbench_evaluation_report_{args.protocol}_{timestamp}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset_source": prov_data.get("source", "xiang709/VRSBench"),
        "protocol": args.protocol,
        "protocol_label": protocol_label,
        "seed": args.seed,
        "sample_count": result.num_samples,
        "model_status": result.status,
        "model_name": result.model,
        "official_metrics": result.official_metrics,
        "custom_diagnostic_metrics": result.custom_diagnostic_metrics,
        "evaluator_version": "2.0.0 (P5-B Metric Hygiene)",
        "git_commit": get_git_commit(),
        "python_version": sys.version,
        "package_versions": get_package_versions(),
        "execution_timestamp": iso_time,
        "provenance_path": str(prov_path),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Evaluation complete. Status: {result.status}")
    print(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
