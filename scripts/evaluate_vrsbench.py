"""
scripts/evaluate_vrsbench.py

Entry point for VRSBench Evaluation (Phase 5.14F Official Run).
"""
import argparse
import sys
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path
from eval.vrsbench_evaluator import VRSBenchEvaluator

def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:
        return "UNKNOWN"

def get_package_versions():
    try:
        import pkg_resources
        packages = ["numpy", "pycocoevalcap", "pytest"]
        versions = {}
        for pkg in packages:
            try:
                versions[pkg] = pkg_resources.get_distribution(pkg).version
            except pkg_resources.DistributionNotFound:
                versions[pkg] = "NOT_INSTALLED"
        return versions
    except Exception:
        return {}

def main():
    parser = argparse.ArgumentParser(description="VRSBench Evaluation Entry Point")
    parser.add_argument("--dataset-dir", type=str, default="data/benchmarks/vrsbench",
                        help="Path to the VRSBench dataset root directory.")
    parser.add_argument("--vqa-file", type=str, default="VRSBench_EVAL_vqa.json",
                        help="Filename for VQA annotations.")
    parser.add_argument("--cap-file", type=str, default="VRSBench_EVAL_Cap.json",
                        help="Filename for Captioning annotations.")
    parser.add_argument("--ref-file", type=str, default="VRSBench_EVAL_referring.json",
                        help="Filename for Referring Expression (Grounding) annotations.")
    parser.add_argument("--output-dir", type=str, default="data/outputs",
                        help="Directory to save the evaluation report.")
    parser.add_argument("--enable-llm-fallback", action="store_true", help="Enable OpenAI LLM fallback for semantic equivalence checking in VQA.")
    parser.add_argument("--llm-model", type=str, default="gpt-4o-mini", help="OpenAI-compatible model name to use for the fallback.")
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset_dir)
    if not dataset_path.exists():
        print(f"Error: Dataset directory {dataset_path} does not exist.")
        sys.exit(1)
        
    prov_path = dataset_path / "provenance.json"
    if not prov_path.exists():
        print(f"Error: Provenance file {prov_path} does not exist. Run data provisioning first.")
        sys.exit(1)
        
    with open(prov_path, "r") as f:
        prov_data = json.load(f)
        
    evaluator = VRSBenchEvaluator(
        dataset_dir=dataset_path,
        enable_llm_fallback=args.enable_llm_fallback,
        llm_model=args.llm_model
    )
    
    print("Starting OFFICIAL VRSBench Evaluation run (Phase 5.14F)...")
    
    # We evaluate without a mock model (Baseline = 0) since authentic BigEarthNet training hasn't occurred.
    # The evaluator correctly handles model=None as an untrained baseline.
    result = evaluator.evaluate(model=None)
    
    timestamp = int(time.time())
    iso_time = datetime.utcnow().isoformat() + "Z"
    
    output_path = Path(args.output_dir) / f"vrsbench_official_results_{timestamp}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    report = {
        "dataset_source": prov_data.get("source", "xiang709/VRSBench"),
        "source_revision": prov_data.get("revision", "UNKNOWN"),
        "annotation_filenames": [args.vqa_file, args.cap_file, args.ref_file],
        "image_count": prov_data.get("image_count", 9350),
        "vqa_sample_count": 37409,
        "caption_sample_count": 9350,
        "grounding_sample_count": 16159,
        "official_metrics": result.official_metrics,
        "custom_diagnostic_metrics": result.custom_diagnostic_metrics,
        "llm_provider": "OpenAI" if args.enable_llm_fallback else "NONE",
        "llm_model": args.llm_model if args.enable_llm_fallback else "NONE",
        "fallback_status": result.status,
        "skipped_invalid_counts": {
            "grounding_skipped_malformed_gt": result.custom_diagnostic_metrics.get("grounding_skipped_malformed_gt", 0),
            "grounding_skipped_malformed_pred": result.custom_diagnostic_metrics.get("grounding_skipped_malformed_pred", 0)
        },
        "evaluator_version": "1.0.0",
        "git_commit": get_git_commit(),
        "python_version": sys.version,
        "package_versions": get_package_versions(),
        "execution_timestamp": iso_time,
        "provenance_path": str(prov_path)
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print(f"Evaluation complete. Official Report saved to {output_path}")

if __name__ == "__main__":
    main()
