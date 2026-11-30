# Predicting robustness from FFN activations

This package reproduces the paper’s development-set experiments for DeepSeek, OLMo, Qwen and Skywork. We read a feed-forward network (FFN) at the end of the prompt and after the model processes its 64th generated token. We compare classifiers using those readings with predictors that see only surface features. The released features, folds and per-case predictions let a reader audit the results on CPU.

## Start with Table 2 on CPU

Use Linux, Python 3.12 and a shell in the package root. A clean environment can be installed with the following commands. Existing environments with these dependencies can start at `export`.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -B experiments/h2_table/run.py
```

Expect `PASS: 1566 predictions; 36 cells;` followed by a new output path. Open `table2.csv` for the reported metrics, `per_fold.csv` for selected layers and penalties, and `per_case.csv` for predictions. Keep Python assertions enabled. This route needs neither model weights nor CUDA.

## Reproduce a specific result

Run the following in the same shell. Use a fresh `work` for each run. The Table 3 command reads the Table 2 fit you just produced. All other commands below use their packaged inputs independently.

```bash
work=$(mktemp -d)
python -B experiments/table1/run.py        --out "$work/t1"
python -B experiments/h2_table/run.py      --out "$work/t2"
python -B experiments/table3/run.py        --input "$work/t2" --out "$work/t3"
python -B experiments/table5/run.py        --out "$work/t46"
python -B experiments/geometry64/run.py    --out "$work/geometry"
python -B experiments/qwen_appendix/run.py --out "$work/t7"
```

| Paper result | Input and operation | Where to check the result in `work` |
|---|---|---|
| Table 1 · cohort | Count label rows, originals and excluded labels from the ledger | `t1/table1.csv`, `t1/excluded.csv` · four models |
| Table 2 · fixed and fold-wise classifiers | Refit on frozen features using nested splits | `t2/table2.csv`, `t2/per_case.csv` · 36 cells, 1,566 predictions |
| Table 3 · layer selection | Aggregate Table 2 outer-fold choices and held-out predictions | `t3/table3.csv` · 12 rows, 114 fold selections |
| Tables 4 and 6 · surface controls | Fit comparisons and compute accuracy and balanced accuracy intervals | `t46/intervals/summary_with_intervals.csv` · 88 intervals |
| Table 5 and Figure 1 · geometry | Center the vectors and refit SV1 for each representation | `geometry/table5.csv`, `geometry/scores.csv`, `geometry/figure1.pdf` · 24 AUCs, 16 panels |
| Table 7 · Qwen layer and endpoint controls | Refit on the 12 labeled Qwen questions | `t7/table7.csv`, `t7/panel_b_per_case.csv` · 16 cells, 216 predictions across both panels |

The [method and submission mapping](docs/METHOD.md) explains layers, splits and model routes. The [Qwen example](docs/QWEN.md) shows all 12 held-out cases. The [data guide](docs/DATA.md) traces the cohort back to official records. The [release manifest](manifest/release_20261129.json) records the manuscript snapshot and expected counts.

## Reproduction from model checkpoints

The frozen-input route above ran on CPU for all tables and Figure 1. Archive mode also rebuilds prompts and classification features from the native tokenizers, archived norms and generation IDs. The collector checks for a complete local snapshot, including the weight shards, in both archive and GPU mode. Use the repository IDs, revisions and hashes in [models.json](experiments/from_weights/models.json).

```bash
# In the checkpoint collection environment
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
cache=/path/to/huggingface/hub
work=$(mktemp -d)
python -B experiments/from_weights/run.py --mode archive --cache "$cache" --out "$work/archive"
# On a compatible CUDA machine with all four pinned model snapshots
python -B experiments/from_weights/run.py --mode gpu --hash-weights --cache "$cache" --out "$work/gpu"
```

The archive route was verified on CPU. All four collector architectures passed reduced-model forward tests. The official Small-track private score (7/14) is evaluated by the organizer.

### Use the collected features for the paper tables

The reference collection used Linux, an RTX 4090, BF16 and SDPA with Python 3.12.3, PyTorch 2.12.1+cu132, Transformers 5.13.0, Accelerate 1.13.0 and NumPy 2.5.4. The CPU analyses used SciPy 1.18.1 and Matplotlib 3.11.2. Within the Hugging Face Hub cache, each snapshot lives at `models--<organization>--<model>/snapshots/<revision>/`. Use `--model Qwen` (or another model name in the manifest) to inspect a single collection. The commands below use a full four-model collection.

```bash
readings="$work/gpu"
python -B experiments/h2_table/run.py      --inputs "$readings" --out "$work/refit2"
python -B experiments/table3/run.py        --input "$work/refit2" --out "$work/selection3"
python -B experiments/table5/run.py        --inputs "$readings" --out "$work/intervals46"
python -B experiments/qwen_appendix/run.py --inputs "$readings" --out "$work/endpoint7"
python -B experiments/geometry64/run.py    --vectors "$readings" --out "$work/geometry5"
```

GPU mode renders prompts, generates greedy prefixes, collects prompt and endpoint norms across FFN layers and saves the geometry vectors. It checks the generated IDs and readings against archived references. In archive mode, the native tokenizers render the 170 original questions and archived norms and generated IDs supply the classification features and Qwen endpoint controls. To use that route, set `readings="$work/archive"`, run the first four commands above with fresh output directories, and run the geometry command **without** `--vectors` to use the packaged vectors.

## How to audit the outputs

- **Table 1.** `table1.csv` counts labeled rows and distinct originals. `excluded.csv` identifies excluded labels. DeepSeek contributes 141 proxy-label rows for 137 originals. The ledger is cross-checked against the classification inputs by ID.
- **Table 2.** Each model contributes nine comparisons. The four compressed inputs contain labels, question groups, per-layer features, surface features and the fixed inner and outer splits. `input_manifest.json` verifies their hashes. Entries prefixed `archive:` identify historical sources by name and are used for provenance only. The fitter checks `expected.csv.gz` after model selection, including held-out class, hyperparameters and probability (absolute error below `1e-8`). The release directory `outputs/h2-table/unified-20261128/` contains `table2.csv` (36 cells, fractions on a 0–1 scale), `main_table.tex`, `per_case.csv` (1,566 predictions), `per_fold.csv` (304 fitted selections) and `audit.json`. For Qwen, surface features alone give 8/12 correct, fold-wise F+D gives 4/12, and fixed-layer-11 F+D gives 8/12.
- **Table 3.** Running `python -B experiments/table3/run.py` on its own reads the archived Table 2 fit. It filters `scope=adaptive`, counts the selected layer once per outer fold, and pools held-out predictions to compute accuracy and balanced accuracy. `table3.csv` reports percentages. `layer_preference.csv` separates unique from tied inner-BA maxima. The script checks 12 paper rows, 522 predictions and 114 selections. The package includes the release export in `outputs/table3/unified-20261128/`.
- **Tables 4 and 6.** The historical directory name is `table5`. The fitter evaluates 11 methods per model, verifies the 870 predictions shared with Table 2 and writes 1,914 held-out predictions and 418 fold selections. In `intervals/summary_with_intervals.csv`, match on `model` and `method`. The `accuracy_low` and `accuracy_high` columns correspond to Table 4, and `BA_low` and `BA_high` to Table 6. Multiply by 100 and round to one decimal place for the paper. The release includes one combined LaTeX table with its own byte-level checksum. For Skywork, OLMo and Qwen, accuracy uses Clopper–Pearson intervals and BA averages Bonferroni-adjusted bounds for the two class recalls. For DeepSeek, the bootstrap resamples 137 original-question groups with replacement, carries all associated rows and takes the 2.5th and 97.5th percentiles across 50,000 draws (seed `20261124`).
- **Table 5 and Figure 1.** The first singular direction is oriented so its largest absolute loading is positive. `scores.csv` contains per-original scores and within-class ECDF ranks. The archived [plot validation](outputs/geometry64/release/plot_validation.json) checks 1,020 scores and their ranks. The figure is also exported as PNG.
- **Table 7.** Panel A compares fold-wise selection across 32 layers with layers 11 and 0 fixed. Panel B uses prompt and endpoint log norms, their difference, and token controls. Both panels use the same 12 held-out questions. The separate `panel_a_per_case.csv` and `panel_b_per_case.csv` contain 108 rows each, and `paired.csv` identifies changes by question. The lookup backs off to the training majority for unseen IDs. All 12 IDs are distinct. Lookup and one-hot ID alone each give 8/12 correct (BA 50.0%). Both the endpoint log norm and its change from the prompt give 11/12 (BA 93.8%), with identical class decisions. The [per-case guide](docs/QWEN.md) gives the decoded tokens. To run the standalone token control, use `python -B experiments/qwen_endpoint/run.py`.

## Compile the manuscript snapshot

The [anonymous manuscript PDF](manuscript/main.pdf) contains Tables 1–7 and Figure 1. Its [Figure 1 image](manuscript/figures/figure1.png) is byte-identical to the [archived geometry export](outputs/geometry64/release/figure1.png). To compare a fresh geometry run across platforms, match `scores.csv` on model, module, representation and original-question ID, then compare the scores and within-class ECDF ranks.

With LaTeX, BibTeX and latexmk installed, run the following from the package root. The statistical analyses and the manuscript can run independently.

```bash
(cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
```

## Competition submission

The `submission/` directory contains the anonymized inference code and frozen probes used for the Small-track competition submission. The evaluator calls `are_robust(model_id, reasoning_effort, problems)` in [the submission entry point](submission/solution.py). The paper's development-set experiments refit probes within each outer training fold. Their regularization grid is `C ∈ {0.1, 1, 10}`. The frozen Skywork competition head uses `C = 300`.

| Model | Supported effort | Frozen prediction rule |
|---|---|---|
| DeepSeek | `low`, `default` | One probe combines the prompt FFN norm and the change in log norm at layer 28. |
| OLMo | `default` | One probe reads the prompt FFN norm at layer 5. |
| Qwen | `default` | Three probes read the prompt norms at layers 11 and 28 and the change in log norm at layer 0. At least two positive votes predict robust. |
| Skywork | `default` | One probe combines the prompt FFN norm and the change in log norm at layer 27. |

The entry point uses a probability threshold of 0.5 for each probe and returns `False` for unsupported model and effort pairs. The included `qwen_length/` directory is a historical baseline. The submitted Qwen route uses the three voting probes. This review copy omits the historical READMEs, uses an English tokenizer self-test and leaves cache discovery to the runtime environment. Third-party licenses are included in `submission/licenses/`.
