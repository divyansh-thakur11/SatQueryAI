# Dataset Status Matrix

| Dataset | Role | Authenticity status | Data currently available? | Provenance status | Training allowed? | Evaluation allowed? | Current blocker | Next legitimate action |
|---|---|---|---|---|---|---|---|---|
| **BigEarthNet.txt** | Primary Training / Fine-Tuning | Authentic Pilot | Metadata only | `IMAGE_ACQUISITION_BLOCKED` | NO | NO | Gated authentication (HF 401/Zenodo 403) | Human logs in and provides authenticated HF_TOKEN |
| **VRSBench** | Public Evaluation | Authentic Benchmark | YES (assuming earlier phase) | Verified | NO (Eval only) | YES | None | Run evaluation when adaptation completes |
| **Yuan-CDVQA** | Change Understanding | Authentic Annotations | Annotations only | `BLOCKED_ON_AUTHOR_RESOURCES` | NO | NO | Authors have not provided raw bitemporal imagery | Await official author release or clarification |
| **ISRO/SAC** | Final Evaluation | Authentic Hidden Set | NO | Pending | NO | NO | Data not provided | Receive data from ISRO/SAC |
