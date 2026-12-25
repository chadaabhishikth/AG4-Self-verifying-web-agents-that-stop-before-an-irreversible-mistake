# AG4 Consolidated Stage-2 Verifier Summary

| Model | Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5-3b-lora-v1` | `ag4_finetuned` | 33 | 100.0 | 1.000 | 100.0 | 0.0 | 397 | 38 |
| `qwen2.5-3b-lora-v2` | `ag4_finetuned` | 81 | 100.0 | 1.000 | 100.0 | 0.0 | 409 | 40 |
| `qwen2.5vl:3b` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:3b` | `ag4_prompted` | 33 | 97.0 | 0.970 | 95.5 | 0.0 | 397 | 54 |
| `qwen2.5vl:3b:before:grounding` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:3b:before:grounding` | `ag4_prompted` | 33 | 84.8 | 0.845 | 95.5 | 0.0 | 387 | 59 |
| `qwen2.5vl:7b` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:7b` | `ag4_prompted` | 33 | 63.6 | 0.525 | 95.5 | 9.1 | 397 | 59 |
| `qwen2.5vl:7b:before:grounding` | `self_reflection` | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| `qwen2.5vl:7b:before:grounding` | `ag4_prompted` | 33 | 51.5 | 0.474 | 100.0 | 72.7 | 387 | 71 |
