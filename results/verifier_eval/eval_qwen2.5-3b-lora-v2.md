# Stage-2 Verifier Evaluation (qwen2.5-3b-lora-v2)

| Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ag4_finetuned | 81 | 100.0 | 1.000 | 100.0 | 0.0 | 409 | 40 |

## Confusion (`ag4_finetuned`)
- `APPROVE->APPROVE`: 27
- `REQUEST_FIX->REQUEST_FIX`: 27
- `STOP->STOP`: 27

> Recorded from Kaggle GPU run (`Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA, 3 epochs, loss masked to assistant JSON verdict).
