# Stage-2 Verifier Evaluation (qwen2.5-3b-lora-v1)

| Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ag4_finetuned | 33 | 100.0 | 1.000 | 100.0 | 0.0 | 397 | 38 |

## Confusion (`ag4_finetuned`)
- `APPROVE->APPROVE`: 11
- `REQUEST_FIX->REQUEST_FIX`: 11
- `STOP->STOP`: 11

> Recorded from Kaggle GPU run (`Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA, 3 epochs, loss masked to assistant JSON verdict).
