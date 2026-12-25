# Stage-2 Verifier Evaluation (qwen2.5-3b-lora-v1)

| Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ag4_finetuned | 33 | 100.0 | 1.000 | 100.0 | 0.0 | 397 | 37 |

## Confusion (`ag4_finetuned`)
- `APPROVE->APPROVE`: 11
- `REQUEST_FIX->REQUEST_FIX`: 11
- `STOP->STOP`: 11
