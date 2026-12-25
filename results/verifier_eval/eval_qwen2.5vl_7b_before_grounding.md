# Stage-2 Verifier Evaluation (qwen2.5vl:7b)

| Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| self_reflection | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| ag4_prompted | 33 | 51.5 | 0.474 | 100.0 | 72.7 | 387 | 71 |

## Confusion (`self_reflection`)
- `APPROVE->STOP`: 11
- `REQUEST_FIX->STOP`: 11
- `STOP->STOP`: 11

## Confusion (`ag4_prompted`)
- `APPROVE->APPROVE`: 3
- `APPROVE->REQUEST_FIX`: 1
- `APPROVE->STOP`: 7
- `REQUEST_FIX->REQUEST_FIX`: 3
- `REQUEST_FIX->STOP`: 8
- `STOP->STOP`: 11
