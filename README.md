# AG4: Self-Verifying Web Agents That Stop Before an Irreversible Mistake

Web agents fail most painfully when they submit a wrong form, delete an item, or complete an unintended checkout. A human checks before clicking **Submit**; agents usually do not. Self-correction by the same model is known to be weak, so AG4 introduces a **two-stage pre-action verifier plug-in** for **BrowserGym + AgentLab** (`GenericAgent`, frozen `Qwen2.5-VL-7B-Instruct` at `temperature = 0`).

1. **Stage 1 — Risk Classifier:** Filters proposed actions into read-only (0 verifier tokens) vs. state-mutating (`submit`, `delete`, `checkout`, `post`, mutating `<a>` links).
2. **Stage 2 — Evidence-Based Verifier:** Cross-checks the user goal against live `AXTree`, DOM form values, and viewport screenshot, returning `Approve`, `Request-a-Fix` ($k \le 2$), or `Stop` before execution.

## Repository Structure

```text
├── configs/              # Model, BrowserGym, and experiment configurations
├── data/                 # Leakage-free training/perturbation data (WebArena stays held out)
├── docs/
│   ├── phase1/           # Final Phase 1 deliverables (report, LaTeX, gap & evidence ledger)
│   ├── planning/         # Project plans, correction plan, and review submissions
│   └── archive/          # Older Phase 1 report draft versions
├── notes/                # ML concepts & study notes (from fundamentals to AG4 models)
├── Papers/               # Literature survey PDFs and journal papers
├── results/              # Experiment outputs (results.jsonl)
├── scripts/              # Harness setup, baseline runners, training & evaluation scripts
├── src/
│   ├── agent/            # BrowserGym / AgentLab GenericAgent wrapper & interception loop
│   ├── stage1_classifier/# Rule-based & learned risk classifiers
│   ├── stage2_verifier/  # Prompted & LoRA fine-tuned evidence verifiers
│   └── utils/            # Logging (results.jsonl), action taxonomy, metrics
└── tests/                # Unit and smoke tests
```

## Evaluation & Data Protocol

- **Evaluation (100% Held Out):** **WebArena** (primary) across 3 random seeds; **WorkArena** as an optional transfer test.
- **Training (Leakage-Free):** Built strictly from non-evaluation sources (**WorkArena L1**, **Mind2Web**, **WebGuard-style action logs**) + programmatic counterfactual form/field perturbations.
- **Baselines:** `plain`, `self-reflection`, and `always-confirm` under `Qwen2.5-VL-7B-Instruct` (`temperature = 0`).
