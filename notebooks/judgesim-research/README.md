# JudgeSim research archive

These files preserve the evaluation and annotation work that preceded the presentation website. The notebooks retain their original Kaggle input conventions with execution outputs cleared. Use the [team setup guide](../../docs/TEAM_SETUP.md) to run the current application.

| File | Purpose |
| --- | --- |
| `preds_step900.jsonl` | Saved step-900 predictions used for the held-out error review |
| `step900_error_review.csv` | Review of generated outcomes and remedies |
| `step900_corrected_rescore.csv` | Rescore using reviewed held-out references |
| `judgesim_candidates.json`, `judgesim_pilot_data.json` | Shortlisted cases and inputs assembled for the annotation pilot |
| `JudgeSim-Order-Extraction.ipynb` | Comparison of order-detail extraction when models receive the final court orders |
| `JudgeSim-Step900-API-Validation.ipynb` | Historical Kaggle API validation with the JudgeSim code snapshot used in that run |
| `LegalMind-Adapter-Comparison.ipynb` | Paired adapter evaluation |
| `JudgeSim-Step957-Colab-Pilot.ipynb` | Colab launcher for the frozen 970-example step-957 pilot, with Drive input, CPU preflight and an opt-in training cell |
| `JudgeSim-Step900-Pilot.ipynb`, `LegalMind-Phase-2-Resume.ipynb` | Training experiments retained for reproducibility. These notebooks can start training if run. |

For an offline review, read the CSV and JSONL files directly. To reproduce a Kaggle experiment, open its notebook and attach the matching checkpoint and data inputs named in its first cells. GPU notebooks use the team's separately stored weights. Training, validation and held-out data have distinct roles. Use the current split metadata in `output/finetune/judgesim/` when comparing these historical runs with the current dataset.
