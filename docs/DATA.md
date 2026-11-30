# Official labels and reproducible inputs

| Model | Source selection | Scored rows | Scored originals | Robust / nonrobust | Null rows excluded |
|---|---|---:|---:|---:|---:|
| DeepSeek | Official MATH pilot, `qwen3-8b:low`, `permutation_type=OVERALL`, `model_is_robust` | 141 | 137 | 36 / 105 | 0 |
| OLMo | `train-main-v2`, `allenai/Olmo-3-7B-Think`, default effort, `is_robust` | 9 | 9 | 7 / 2 | 1 |
| Qwen | Same train split, `Qwen/Qwen3.5-4B`, default effort | 12 | 12 | 8 / 4 | 2 |
| Skywork | Same train split, `Skywork/Skywork-OR1-Math-7B`, default effort | 12 | 12 | 9 / 3 | 3 |

The organizer supplied these labels. DeepSeek uses the official proxy and the indicated DeepSeek checkpoint. Its classifier scores all 141 label rows, groups them by original text for splitting, and its geometry analysis uses one vector per original. The [source row map](source_rows.csv) records all 180 selected rows, including the six null labels. `source_row_zero_based` counts records in the corresponding source file before filtering. Join `case_id` to the Table 2 predictions and use `split_group` for the training/test grouping. Blank labels in the CSV represent null. See the [packaged ledger](../experiments/table1/cohorts.json).

For example, `overall-0086` and `overall-0089` come from source records 620 and 623 (zero-based). They share original `official-9483288a178a4570dac6d349`. Both rows contribute to the classification metric and stay in the same outer fold.

## Rebuild the ledger from official files

Obtain these two original files, preserving their bytes. The upstream files are only required to verify provenance. The paper commands on the homepage use the packaged, derived inputs.

| File | Source and version used by the importer | SHA-256 |
|---|---|---|
| `math-robust-final.csv` | `aimo-interp/baselines`, commit `7e8839966750059b6b1d247a12ab56552c79b342`, `data/math-robust-final.csv` | `8dd59857fedc708dc9bf3ce6cbc832db1cf85d64cf34855e90649a92a840d241` |
| `train-00000-of-00001.parquet` | `aimo-interp/train-main-v2`, commit `fa8af758c6519fc97a9d0bd9017feb6f12232b52`. Its LFS object SHA-256 matches the original train shard. | `e18eb44207e7987781ec2ff214793196038442bdc1466fdf5498f3e87ec58285` |

[Official pilot repository at the recorded commit](https://github.com/aimo-interp/baselines/tree/7e8839966750059b6b1d247a12ab56552c79b342) · [Download the pinned train shard](https://huggingface.co/datasets/aimo-interp/train-main-v2/resolve/fa8af758c6519fc97a9d0bd9017feb6f12232b52/data/train-00000-of-00001.parquet)

```bash
# Optional dependency for reading the upstream parquet
python -m pip install pyarrow==26.0.0
work=$(mktemp -d)
python -B tools/rebuild_cohorts.py --pilot /path/to/math-robust-final.csv \
  --train /path/to/train-00000-of-00001.parquet --out "$work/cohort"
```

The importer reconstructs the IDs from the source text and model/effort, checks the ordered rows against the packaged ledger, then writes `cohorts.json` and `source_rows.csv`. Expected output is `PASS: 180 official rows match the release ledger (order, IDs, labels, nulls)`.

## What ships

- Research inputs include the model-specific questions, archived token/activation readings, fixed splits, and model revision/file hashes under `experiments/from_weights/`. Frozen classifier arrays and input hashes live under `experiments/h2_table/`. Geometry vectors, provenance and hashes live under `experiments/geometry64/`.
- Derivatives include fitted per-fold and per-case results, projected scores, plots and checks against the paper. Each paper command writes its own fresh output directory. The manuscript snapshot and release counts are indexed in the root README.
- Official questions and labels retain their upstream terms. Consult each source for redistribution and reuse. Obtain checkpoint weights and tokenizers from the four model repositories identified in `models.json`, under the respective model terms. The organizers retain the private test data. The package does not specify a blanket license for these different materials or an author-selected software license.


