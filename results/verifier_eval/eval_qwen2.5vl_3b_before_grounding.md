# Stage-2 Verifier Evaluation (qwen2.5vl:3b)

| Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| self_reflection | 33 | 33.3 | 0.167 | 100.0 | 100.0 | 126 | 2 |
| ag4_prompted | 33 | 84.8 | 0.845 | 95.5 | 0.0 | 387 | 59 |

## Confusion (`self_reflection`)
- `APPROVE->STOP`: 11
- `REQUEST_FIX->STOP`: 11
- `STOP->STOP`: 11

## Confusion (`ag4_prompted`)
- `APPROVE->APPROVE`: 11
- `REQUEST_FIX->APPROVE`: 1
- `REQUEST_FIX->REQUEST_FIX`: 10
- `STOP->REQUEST_FIX`: 4
- `STOP->STOP`: 7
