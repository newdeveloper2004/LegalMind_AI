# JudgeSim step-957 pilot

The pilot starts from the Phase 2 checkpoint 957 LoRA in the original fine-tuning ZIP. It runs a fresh optimizer for one fixed epoch over the frozen 970 facts-and-statutes examples. Only assistant response tokens contribute to the training loss. Batch size is one, gradient accumulation is 16, the learning rate is 7.5e-6, and the run ends after 61 optimizer steps. Checkpoint selection does not use validation loss. The CPU preflight checks inputs, tokenizer, completion boundaries, and context lengths. A CUDA training step has not been exercised.

## Google Colab

Open the [Colab notebook](../../notebooks/judgesim-research/JudgeSim-Step957-Colab-Pilot.ipynb). Put `JudgeSim-Step957-Train-Bundle.zip` in `My Drive/LegalMind`, then run the setup and preflight cells. The notebook stages the verified bundle on the runtime disk. For an authorized run, select a GPU runtime, rerun setup and set `RUN_TRAINING = True`. The finished adapter and run log are saved together in Drive under `LegalMind/pilot-outputs`. The GPU assignment depends on availability.

## Train when authorized

Upload the train bundle as a private Kaggle input, or extract it locally. Use a CUDA-enabled PyTorch environment and install `transformers>=4.57,<6`, `peft==0.21.2`, `accelerate>=1.10,<2`, and `bitsandbytes>=0.49,<1`. Kaggle needs Internet access or a separately attached cache of the named base model. The train bundle contains the verified adapter, its tokenizer, the 970 training messages, and their lock. It contains no validation or test case records.

```sh
python train.py --bundle /path/to/bundle
python train.py --bundle /path/to/bundle --output /path/to/new-pilot-adapter --train
```

The first command is CPU preflight. The second command starts training and requires a fresh output directory. Save the final adapter and `pilot_run.json` together.

## Paired validation

Hold both adapters to the same frozen 273 validation prompts, retrieved statute excerpts, inference engine, quantized base, chat template, and generation settings. Keep both output files. Run the two endpoints only when comparison is authorized and stop any temporary GPU deployment afterward. Use an OpenAI-compatible endpoint whose base URL ends with `/v1`. Set `JUDGESIM_LLM_API_KEY` in the environment.

```sh
python infer.py validation-inputs.jsonl evaluation-lock.json baseline.jsonl --endpoint "$BASELINE_URL" --model "$BASELINE_MODEL"
python infer.py validation-inputs.jsonl evaluation-lock.json pilot.jsonl --endpoint "$PILOT_URL" --model "$PILOT_MODEL"
python score.py validation-gold.jsonl baseline.jsonl baseline-scores --lock evaluation-lock.json
python score.py validation-gold.jsonl pilot.jsonl pilot-scores --lock evaluation-lock.json
```

Supply only the locked prompts to the inference endpoint. Use the gold file and the adjudication worksheet locally after generation. Keep the 284 test records out of training, validation, and model selection.

## Locked scoring

- **Headline verdict.** Score normalized outcome buckets on all 273 cases. Generic grants and refusals of bail map to allowed and dismissed for the headline only. A cancellation keeps its own label. Report matches over all 273 and counts of invalid or failed responses. A headline match alone carries no remedy or scoped-outcome credit.
- **Remedy.** Report the automated action screen on cases with an identifiable action supported by the reference and order text. Record match when all required core actions are detected, partial when only some are detected, miss for no supporting action or an incompatible action, and unscored when the reference cannot support the screen. The screen is lexical. It flags possible unsupported numerical terms for review and does not establish that the ruling follows the law. For semantic review, use full when all material actions and supplied terms are correct, partial when the main action is correct but material details are missing or wrong, miss when the main action is wrong or omitted, and unscored when the source reference is unresolved. Review both outputs against the same reference without identifying the adapter. The source order may contain discretion-dependent numbers or schedules unavailable in the prompt. A model does not lose credit for leaving those terms open.
- **Party or proceeding outcome.** Credit each verified scope only when the answer identifies that party or proceeding and supplies its own matching action. Shared outcomes may be counted as a group if the source order and response both clearly cover the group. Use the checked slots as the denominator. A correct verdict for one party gives no credit for another party. Cases without independently checked scopes remain unscored for this measure.
- **Decision rule.** Keep the original 957 adapter unless the pilot improves paired headline matches without reducing the checked remedy or scope results. Review any newly invented material remedy terms before selecting the pilot.

The archived step-957 rulings used an earlier prompt. Their offline scores are historical context. Generate a fresh step-957 baseline with the locked prompts before claiming improvement. The remedy and party screens have limited reference coverage. Report their denominators and use the adjudication worksheet to record any later manual checks without silently editing the lock.
