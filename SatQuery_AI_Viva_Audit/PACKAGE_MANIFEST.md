# SatQuery AI — Technical Code Audit & Viva Package Manifest

This lightweight source-code package (`SatQuery_AI_Viva_Audit`) preserves the original repository structure of **SatQuery AI** while excluding multi-gigabyte datasets, model weights, build artifacts, caches, virtual environments, and secrets.

---

## Included Folders & Files

| Path | Files | Uncompressed Size | Purpose |
| :--- | ---: | ---: | :--- |
| `backend/` | 37 | 353.0 KB | FastAPI backend: `main.py`, `config.py`, API routes (`api/`), schemas & task/execution models (`models/`), agentic controller, query router, specialist registry, optical/SAR, ChangeFormer, VQA, land-cover, fusion, personalization, actionability, and report services (`services/`). |
| `frontend/` | 35 | 265.1 KB | React + Vite + Tailwind frontend source (`src/`), public icon (`public/favicon.svg`), `index.html`, `package.json`, `package-lock.json`, `tsconfig.json`, `vite.config.js`. |
| `models/ChangeFormer/` | 46 | 288.6 KB | ChangeFormer neural architecture source code, dataset loaders, evaluation/training scripts, `requirements.txt`, `LICENSE`, `README.md`. |
| `cdvqa/` | 6 | 29.0 KB | Change Detection VQA (CDVQA) dataset, model, training, inference, evaluation, and official Yuan et al. adapter. |
| `levir_cd/` | 6 | 37.9 KB | LEVIR-CD configuration, loader, manifest, EDA, and preprocessing modules. |
| `eval/` | 7 | 70.8 KB | Benchmark evaluators (`vrsbench_evaluator.py`, `vrsbench_adapter.py`, `vrsbench_sampler.py`, `cdvqa_evaluator.py`, `rsvqa_evaluator.py`, `run_all_evaluations.py`, `common.py`). |
| `scripts/` | 16 | 81.9 KB | Training, inference, dataset preparation, acquisition, and smoke-test scripts. |
| `tests/` | 31 | 324.6 KB | Full automated pytest test suite covering orchestration, routing, geospatial/SAR, ChangeFormer, VQA, reports, and benchmark hygiene. |
| `docs/` | 42 | 284.9 KB | Architecture documentation, phase reports, handover reports, compliance matrices, and ISRO evaluation report (`.md` & `.json`). |
| `data/` *(logs & manifests only)* | 16 | 674.0 KB | Lightweight evaluation logs & dataset provenance JSONs: `data/manifests/`, `data/processed/`, `data/outputs/*.json`, `data/outputs/sprint_verification/*.json`, `data/benchmarks/vrsbench/provenance.json`, `data/raw/cdvqa_official/manifest.json`, `data/samples/prepare_optical_sar_samples.py`. |
| Root configs & audit docs | 12 | 178.1 KB | `README.md`, `requirements.txt`, `.env.example`, `.gitignore`, `SATQUERY_AI_*.md/.json`, `phase5_11_readiness_report.md`, `project_audit_summary.md`. |

---

## Excluded Folders & Assets

| Excluded Path / Pattern | Reason |
| :--- | :--- |
| `node_modules/`, `frontend/dist/` | Reinstallable npm packages and generated production build artifacts. |
| `.venv/`, `.venv2/` | Local Python virtual environments (~1.14 GB). |
| `__pycache__/`, `.pytest_cache/`, `*.pyc` | Python bytecode and test caches. |
| `.git/`, `.vscode/`, `.idea/` | Version-control history and local IDE configuration folders. |
| `data/benchmarks/vrsbench/Images_val/`, `VRSBench_EVAL_*.json` | Large external benchmark imagery (9,350 PNGs, ~4.0 GB) and raw annotation dumps. |
| `data/raw/levir_cd/`, `data/samples/*/*.png`, `test_satellite.jpg` | Raw satellite imagery and binary sample images. |
| `models/checkpoints/` (`*.pt`, `*.pth`, `*.ckpt`) | Trained model weights (`best_ckpt.pt` 156.6 MB, `satquery_rs_resnet18_eurosat.pt` 42.7 MB). |
| `models/ChangeFormer/{samples_LEVIR,samples_DSIFN,vis,images}/` | Upstream sample imagery and visualization PNGs/JPEGs. |
| `data/uploads/`, `data/interim/`, `data/outputs/*.png`, `data/outputs/sprint_verification/*.pdf` | Runtime uploads, intermediate directories, and generated binary outputs. |
| `docs/figures/`, `docs/*.docx` | Large report figure PNGs (~6.0 MB) and Word export binary. |
| `.env`, `backend/.env`, `*.key`, `*.pem` | All secrets, credentials, and API keys (only `.env.example` is included). |

---

## Security Check
- Verified **0** `.env` / credential / weight files present.
- Verified **0** hardcoded API key patterns present.
