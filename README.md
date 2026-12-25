# AG4: Self-Verifying Web Agents That Stop Before an Irreversible Mistake

Web agents fail most painfully when they submit a wrong form, delete an item, or complete an unintended checkout. A human checks before clicking **Submit**; agents usually do not. Self-correction by the same model is known to be weak, so AG4 introduces a **two-stage pre-action verifier plug-in** for **BrowserGym + AgentLab**:

1. **Stage 1 — Risk Classifier** (`src/stage1_classifier/`):
   - **Rule-based baseline** (`reversibility.py`): inspects action type, element role/tag/type, labels, and mutating `<a>` `href`/`data-method` attributes (`94.7%` zero-token read-only bypass on 1,218 real Mind2Web actions).
   - **Learned variant** (`learned.py`): zero-dependency TF-IDF + L2 Logistic Regression with tunable threshold `τ` (`scripts/eval_stage1_ablation.py`).
2. **Stage 2 — Evidence-Based Verifier** (`src/stage2_verifier/`):
   - Extracts live `AXTree` form values + inline action grounding (`[resolves to role "name"]`) + optional screenshot.
   - Returns strict JSON `APPROVE`, `REQUEST_FIX` (bounded retry cap `k ≤ 2`), or `STOP` before execution.
   - Supports both prompted VLMs (`qwen2.5vl:3b` / `qwen2.5vl:7b` via Ollama) and fine-tuned QLoRA (`checkpoints/ag4_verifier_lora/`, `Qwen/Qwen2.5-3B-Instruct`).

## Verified Results Summary

| Model / Split | Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Tok (P/C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5vl:3b` (v1) | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 / 2 |
| `qwen2.5vl:7b` (v1) | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 / 2 |
| `qwen2.5vl:7b` (v1, before grounding) | `ag4_prompted` | 33 | 51.5 | 0.474 | 100.0 | 72.7 | 387 / 71 |
| `qwen2.5vl:7b` (v1, after grounding) | `ag4_prompted` | 33 | 63.6 | 0.525 | 95.5 | 9.1 | 397 / 59 |
| `qwen2.5vl:3b` (v1, before grounding) | `ag4_prompted` | 33 | 84.8 | 0.845 | 95.5 | 0.0 | 387 / 59 |
| `qwen2.5vl:3b` (v1, after grounding) | `ag4_prompted` | 33 | 97.0 | 0.970 | 95.5 | 0.0 | 397 / 54 |
| **`qwen2.5-3b-lora-v1`** | **`ag4_finetuned`** | **33** | **100.0** | **1.000** | **100.0** | **0.0** | **397 / 37** |
| **`qwen2.5-3b-lora-v2`** | **`ag4_finetuned`** | **81** | **100.0** | **1.000** | **100.0** | **0.0** | **409 / 40** |

- **Real-World Mind2Web Stage-1 Audit** (150 tasks, 1,218 actions): `94.7%` read-only bypass (`1,153` zero-token steps), `65` mutating actions flagged (`results/mind2web_ood_stage1.json`).
- **Saved MiniWoB++ Trace Replay** (616 steps, 0 errors): `141` mutating flagged, `475` read-only bypassed (`77.1%`).
- **Live MiniWoB++ AG4 Episodes** (`results/ag4_miniwob_live.jsonl`): exposed unlabeled `<span>` trash icon blind spot (`email-inbox-delete`) and premature `APPROVE` under repeated `fill(..., press_enter=True)` (`book-flight`).
- **Unit Tests:** `42 / 42` passing (`python -m unittest discover -s tests -q`).

## Quickstart Commands

```powershell
# 1. Run unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Launch zero-Docker interactive viva demo (http://127.0.0.1:8088)
.\.venv\Scripts\python.exe demo\app.py
# (Add --ollama --model qwen2.5vl:3b for live LLM Stage-2 verification)

# 3. Build leak-free counterfactual v2 dataset (243 train / 81 val, 6 families)
.\.venv\Scripts\python.exe scripts\build_verifier_dataset.py --per-family 18 --suffix _v2

# 4. Run Stage-1 rule-based vs learned TF-IDF+LR ablation
.\.venv\Scripts\python.exe scripts\eval_stage1_ablation.py

# 5. Regenerate Stage-2 summary table and publication figures
.\.venv\Scripts\python.exe scripts\analyze_results.py

# 6. Run live BrowserGym MiniWoB++ episodes
.\.venv\Scripts\python.exe scripts\run_ag4.py --benchmark miniwob --config configs\model_qwen25vl_3b_ollama.yaml --subset configs\miniwob_mutating_eval.yaml --no-screenshot
```

## Repository Structure

```text
├── checkpoints/          # Trained LoRA adapter (ag4_verifier_lora/) & Stage-1 TF-IDF+LR model
├── configs/              # Model, MiniWoB++, and WebArena task configurations
├── data/processed/       # Leak-free counterfactual verifier splits (v1 & v2)
├── demo/app.py           # Zero-dependency live interactive viva demo web app
├── docs/phase1/          # Final LaTeX report + compiled 8-page PDF
├── notebooks/            # Kaggle/Colab QLoRA fine-tuning notebook
├── results/              # Eval summaries, confusion matrices, Mind2Web OOD audit, Stage-1 ablation
├── scripts/              # Dataset builder, Stage-1/2 evals, LoRA training, BrowserGym runners
├── src/
│   ├── agent/            # BrowserGym / AgentLab GenericAgent wrapper
│   ├── stage1_classifier/# Rule-based (reversibility.py) & learned (learned.py) risk classifiers
│   ├── stage2_verifier/  # Evidence extractor, prompted verifier, AG4 hook
│   └── utils/            # Logging (results.jsonl), trace saver, metrics
└── tests/                # 42 unit tests covering Stage 1, Stage 2, datasets, runner & edge cases
```
