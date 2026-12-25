# Stage-1 Risk Classifier Ablation (Rule-Based vs. Learned TF-IDF + LR)

| Method | N | Acc (%) | Precision | Recall | F1 | Read-Only Bypass (%) | Mutating-Link Miss (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_based` | 162 | 95.7 | 0.920 | 1.000 | 0.959 | 45.7 | 0.0 |
| `tfidf_lr (tau=0.25)` | 162 | 87.0 | 0.794 | 1.000 | 0.885 | 37.0 | 0.0 |
| `tfidf_lr (tau=0.35)` | 162 | 95.7 | 0.920 | 1.000 | 0.959 | 45.7 | 0.0 |
| `tfidf_lr (tau=0.50)` | 162 | 100.0 | 1.000 | 1.000 | 1.000 | 50.0 | 0.0 |
| `tfidf_lr (tau=0.65)` | 162 | 99.4 | 1.000 | 0.988 | 0.994 | 50.6 | 100.0 |
| `tfidf_lr (tau=0.80)` | 162 | 93.8 | 1.000 | 0.877 | 0.934 | 56.2 | 100.0 |
