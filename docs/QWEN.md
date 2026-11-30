# Does Qwen layer 0 track the endpoint token?

Table 7 compares held-out predictions on 12 labeled Qwen questions. Fixing layer 0 holds the layer constant in every outer fold. `D₀` is the change in log FFN norm. The exact-ID predictor looks up the endpoint ID in the training fold and falls back to the training prior for unseen IDs. The character-category predictor pools tokens by decoded character type. For the full controls, including combined predictors, open `table7.csv` and `panel_b_per_case.csv` from the Table 7 command in the [README](../README.md).

| Predictor | Correct | Balanced accuracy | TP / TN / FP / FN |
|---|---:|---:|---|
| D₀ | 11/12 | 0.9375 | 7 / 4 / 0 / 1 |
| Exact token ID | 8/12 | 0.5000 | 8 / 0 / 4 / 0 |
| Character category | 7/12 | 0.5625 | 5 / 2 / 2 / 3 |

In fold 1, token 198 decodes to a newline. The label is 0. The training fold contains zero occurrences of ID 198, so the lookup gives the prior 8/11 and predicts 1. `D₀ = −0.48505` gives a predicted probability of 0.38657 and class 0. Compare the rows with `method=lookup` and `method=D0` for the same `case_id`.

## All held-out questions

The case prefixes identify rows in the full CSV. Token text uses JSON escaping to make whitespace visible. Labels and predictions use 1 for robust.

| Fold | Case prefix | Token ID | Token text | Train ID matches | Label | D₀ prediction | Lookup | Category |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 0 | `08afbabd35` | 283 | `" ="` | 0 | 1 | 1 | 1 | 0 |
| 1 | `2739c148cd` | 198 | `"\n"` | 0 | 0 | 0 | 1 | 1 |
| 2 | `3562eb1ddf` | 3 | `"$"` | 0 | 1 | 1 | 1 | 0 |
| 3 | `37ed877721` | 13007 | `"Also"` | 0 | 1 | 1 | 1 | 1 |
| 4 | `6d7db84ea9` | 18 | `"3"` | 0 | 0 | 0 | 1 | 0 |
| 5 | `74bbced10b` | 17955 | `" digits"` | 0 | 1 | 1 | 1 | 1 |
| 6 | `8e94caa1de` | 16 | `"1"` | 0 | 0 | 0 | 1 | 0 |
| 7 | `dd1437104e` | 1596 | `"We"` | 0 | 1 | 1 | 1 | 1 |
| 8 | `e845d18ce8` | 90 | `"{"` | 0 | 0 | 0 | 1 | 1 |
| 9 | `f72edd93d4` | 421 | `" that"` | 0 | 1 | 1 | 1 | 1 |
| 10 | `fa8459eb36` | 79 | `"p"` | 0 | 1 | 1 | 1 | 1 |
| 11 | `fc05ecc5bc` | 220 | `" "` | 0 | 1 | 0 | 1 | 0 |

All 12 endpoint IDs are distinct, so all 12 lookup predictions use the training prior. These observations support a comparison against lookup and coarse character categories on this cohort. The data leave the effect of recurring token identities and richer surface features open.
