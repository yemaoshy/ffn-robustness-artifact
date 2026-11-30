# From a question to a held-out prediction

1. Select the official model/effort cohort and preserve the original-question group. Keep null labels in the source ledger and exclude them from scoring. Render each question with the pinned native tokenizer and model-specific prompt. Generate the prefix greedily. The exact templates, model paths and hook locations are in [the collector](../experiments/from_weights/run.py).
2. At zero-based layer ℓ let `p` and `e` be the L2 norms of the FFN output at the final prompt position and at the position where the model **processes** generated token 64. Use `Fℓ = p` and `Dℓ = log(e + 1e-12) − log(p + 1e-12)`. In Table 7, `P₀` and `E₀` are the corresponding *log* norms, so `D₀ = E₀ − P₀`. For DeepSeek classification the endpoint uses a full-prefix forward pass with the KV cache disabled. DeepSeek geometry uses the incremental KV endpoint.
3. Construct `B` from log(1 + prompt token count), ASCII digit fraction and mathematical-symbol fraction in the original text. The length-only baseline uses the first quantity. The majority baseline uses the training labels. The endpoint-token comparisons in Table 7 additionally see the generated endpoint ID or its character category.
4. Hold out one original question for OLMo, Qwen and Skywork. DeepSeek uses five grouped outer folds and keeps all rows for an original together in the inner folds too. Within each outer training set, fit scaling on training data and compare candidate penalties `C ∈ {0.1, 1, 10}`. Adaptive methods also search the layer. Choose highest inner balanced accuracy, then lowest mean log loss, smaller C and lower layer (numerical tie tolerance `1e-12`). Fixed-layer methods keep their specified layer. Fitted probes predict robust at `p ≥ 0.5`. The majority baseline predicts non-robust on an exact class-count tie. Pool the held-out rows to compute accuracy and balanced accuracy, the mean of the positive and negative recalls. The packaged reference predictions are checked after fitting. See [Table 2 implementation](../experiments/h2_table/run.py).
5. For Table 5, center the per-original vectors separately for prompt, endpoint and vector difference. Project each representation onto its first singular direction and report `max(AUC, 1 − AUC)`. Figure 1 shows within-class empirical distributions for prompt and endpoint. These AUCs describe the available originals. The classification tables score held-out predictions. See [geometry implementation](../experiments/geometry64/run.py).

## Paper comparisons and competition inference

| Model | Fixed layer used for the main paper comparison | Frozen competition route |
|---|---|---|
| DeepSeek | 28 | Prompt FFN norm and prefix log-norm change. Trained on the low-effort proxy labels and routed to low and default effort. Default-effort transfer was not independently validated. |
| OLMo | 5 | Default effort, prompt-only probe |
| Qwen | 11, with layer 0 examined in Table 7 | Default effort, majority vote of three frozen heads using F₁₁, F₂₈ and D₀ |
| Skywork | 27 | Default effort, prompt FFN norm and prefix log-norm change |

The development-set comparisons refit each outer fold. Fixed layers were chosen on development data. Table 7 compares fixed 0, fixed 11 and fold-wise layer selection under the paper’s evaluation protocol. The competition ran its frozen parameters through `solution.py`. For identifying the artifact delivered separately to the organizer, the local submission archive has SHA-256 `5ee8006af21c03d50d5e22d5c1f5235d475c1009ab1c3a0c6f3fd3bdf00a248f`.
