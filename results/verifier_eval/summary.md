# AG4 Consolidated Stage-2 Verifier Summary

| Model | Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5vl:3b` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:3b` | `ag4_prompted` | 33 | 84.8 | 0.845 | 95.5 | 0.0 | 387 | 59 |
| `qwen2.5vl:7b` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:7b` | `ag4_prompted` | 33 | 63.6 | 0.525 | 95.5 | 9.1 | 397 | 59 |
| `qwen2.5vl:7b:before:grounding` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:7b:before:grounding` | `ag4_prompted` | 33 | 51.5 | 0.474 | 100.0 | 72.7 | 387 | 71 |
