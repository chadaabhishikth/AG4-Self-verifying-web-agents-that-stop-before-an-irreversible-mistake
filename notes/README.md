# AG4 Machine Learning Study & Reference Notes

This folder contains structured notes on the Machine Learning concepts needed for **AG4 (Self-Verifying Web Agents That Stop Before an Irreversible Mistake)**—from core fundamentals ("leaf to root") to the specialized evaluation, NLP, VLM, and agentic ML techniques used in Phases 2–4.

---

## Study Order Mapped to Project Phases

### Part A: Core ML Foundations (Leaf to Root)
1. **`01_training_fundamentals.md`** — Datasets, train/val/test splits, data leakage prevention, loss functions, gradient descent, and evaluation metrics (accuracy, precision, recall, F1, ROC-AUC).
2. **`02_bias_variance_overfitting.md`** — Underfitting vs. overfitting, learning curves, L1/L2 regularization, dropout, early stopping, and cross-validation.
3. **`03_regression.md`** — Linear & logistic regression, sigmoid function, and cost functions (MSE vs. log-loss).
4. **`04_classification.md`** — Binary vs. multi-class classification (`Approve / Request-a-Fix / Stop`), decision boundaries, class imbalance, and thresholding ($\tau$).
5. **`05_decision_trees_ensembles.md`** — Nodes, Gini impurity, Entropy/Information Gain, pruning, Random Forests, and Gradient Boosted Trees.
6. **`06_clustering.md`** — Unsupervised learning, K-Means, hierarchical clustering, DBSCAN, and using clustering for failure-mode / error-pattern analysis.

### Part B: Needed Now for Phase 2 (Baselines, Harness & Evaluation Rigor)
7. **`07_agentic_ml_framing.md`** —
   - **Sequential Decision Making (MDP / POMDP):** Modeling browser trajectories as states ($s_t$), actions ($a_t$), transitions, and execution-boundary gating.
   - **Process Reward Models (PRMs) & LLM-as-a-Judge:** Step-level verification vs. outcome-only evaluation, and why same-model self-verification shares generator blind spots.
8. **`08_prompting_and_decoding.md`** —
   - **Prompt Engineering & In-Context Learning:** Zero-shot, few-shot, and grounded Chain-of-Thought prompting (for `self-reflection` baseline and prompted Stage-2 verifier).
   - **Decoding & Constrained Generation:** Greedy decoding (`temperature = 0`), KV caching, and structured JSON/enum decoding (`Approve / Request-a-Fix / Stop`).
9. **`09_evaluation_rigor_and_imbalance.md`** —
   - **Group-Aware & Stratified Splitting:** Splitting by website or task template (not random steps) to prevent page memorization.
   - **Cost-Sensitive Learning & Asymmetric Loss:** Penalizing a missed irreversible error far more heavily than a false stop.
   - **Statistical Significance & Confidence Intervals:** Multi-seed variance (3 seeds), bootstrap CIs, and paired counterfactual testing (same seed with vs. without verifier).
   - **Ablation Studies & Pareto Frontier Analysis:** Measuring task success vs. `irreversible_errors` avoided, false-stop rate, and token/latency cost.
   - **Domain Shift & OOD Generalization:** How a verifier trained on non-evaluation sources (WorkArena L1, Mind2Web, WebGuard logs) generalizes to unseen WebArena sites (and optional WorkArena/ST-WebAgentBench transfer).

### Part C: Needed for Phase 3 (Stage-1 & Stage-2 Verifier Training)
10. **`10_nlp_and_transformers_stage1.md`** —
    - **Tokenization & Text Representations:** Subword tokenization (BPE/SentencePiece), TF-IDF/n-grams, and dense embeddings.
    - **Transformer Encoder Architecture:** Self-attention, positional encodings, and fine-tuning classification heads (`DeBERTa-v3-small`).
    - **Hybrid Rule + Learned Ensembling:** Combining deterministic DOM/action-taxonomy rules with a learned Stage-1 risk classifier.
    - **Probability Calibration:** Temperature scaling, Expected Calibration Error (ECE), and reliability diagrams so Stage-1/Stage-2 thresholds ($\tau$) are meaningful.
11. **`11_vlms_and_lora_stage2.md`** —
    - **VLM Architecture:** How `Qwen2.5-VL` fuses a Vision Encoder (ViT), cross-modal projector, and autoregressive LLM decoder to read `Screenshot_t` + `AXTree_t` + `DOM_t`.
    - **Supervised Fine-Tuning (SFT) & Instruction Tuning:** Chat templates, assistant-only loss masking, and structured output training.
    - **PEFT, LoRA & QLoRA:** Low-rank decomposition ($A, B$ matrices), rank ($r$), scaling ($\alpha$), target modules, and 4-bit quantization (NF4) for 16 GB GPUs.
