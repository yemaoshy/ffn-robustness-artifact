"""Recompute Table 5 and Figure 1 from paired prompt and endpoint vectors."""

import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
LAYERS = {"DeepSeek": 28, "OLMo": 5, "Qwen": 11, "Skywork": 27}


def project(matrix):
    centered = matrix - matrix.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    assert s[0] > s[1] and np.isfinite(s).all()
    vector = vt[0] * np.sign(vt[0, np.argmax(np.abs(vt[0]))])
    return centered @ vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, default=HERE / "vectors")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    parent = PACKAGE / "outputs/geometry64"
    parent.mkdir(parents=True, exist_ok=True)
    out = args.out or Path(tempfile.mkdtemp(dir=parent, prefix="run-"))
    if args.out:
        out.mkdir(parents=True)
    hashes = json.loads((HERE / "sha256.json").read_bytes())
    paper = (PACKAGE / "manuscript/appendix_en.tex").read_text()
    fig = plt.figure(figsize=(11, 9), layout="constrained")
    panels = dict(
        zip(
            ["Skywork", "DeepSeek", "OLMo", "Qwen"],
            fig.subfigures(2, 2).flat,
            strict=True,
        )
    )
    tex = []
    with (
        (out / "table5.csv").open("x", newline="") as f,
        (out / "scores.csv").open("x", newline="") as g,
    ):
        table, scores = csv.writer(f), csv.writer(g)
        table.writerow(
            [
                "model",
                "module",
                "n",
                "prompt_Astar",
                "endpoint_Astar",
                "difference_Astar",
            ]
        )
        scores.writerow(
            ["model", "module", "representation", "id", "label", "sv1_score", "ecdf"]
        )
        for model, layer in LAYERS.items():
            path = args.vectors / f"{model}.npz"
            if args.vectors.resolve() == (HERE / "vectors").resolve():
                assert (
                    hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
                )
            data = json.loads(
                gzip.decompress(
                    (HERE.parent / f"h2_table/inputs/{model}.json.gz").read_bytes()
                )
            )
            with np.load(path, allow_pickle=False) as v:
                ids, y = v["ids"].tolist(), v["labels"]
                assert y.dtype == bool and len(ids) == len(set(ids))
                assert dict(zip(ids, y, strict=True)) == dict(
                    zip(
                        data["groups" if model == "DeepSeek" else "ids"],
                        data["labels"],
                        strict=True,
                    )
                )
                panel = panels[model]
                panel.suptitle(
                    f"({'ABCD'[list(panels).index(model)]}) {model}", weight="bold"
                )
                axes = panel.subplots(2, 2)
                for row, mod in enumerate(["rmsnorm", f"ffn{layer}"]):
                    a, b = (v[f"{mod}_t{t:03}"].astype(float) for t in [0, 64])
                    assert a.shape == b.shape and len(a) == len(ids)
                    values = []
                    for j, (rep, x) in enumerate(
                        [("prompt", a), ("endpoint", b), ("difference", b - a)]
                    ):
                        s = project(x)
                        delta = s[y, None] - s[~y][None, :]
                        auc = ((delta > 0) + 0.5 * (delta == 0)).mean()
                        values.append(max(auc, 1 - auc))
                        for lab, color, style in [
                            (True, "#0072b2", "-"),
                            (False, "#d55e00", "--"),
                        ]:
                            idx = np.flatnonzero(y == lab)
                            idx = idx[np.argsort(s[idx], kind="stable")]
                            ranks = np.arange(1, len(idx) + 1) / len(idx)
                            scores.writerows(
                                (model, mod, rep, ids[i], lab, s[i], rank)
                                for i, rank in zip(idx, ranks, strict=True)
                            )
                            if j < 2:
                                ax = axes[row, j]
                                pad = np.ptp(s) * 0.06
                                ax.step(
                                    [min(s) - pad, *s[idx], max(s) + pad],
                                    [0, *ranks, 1],
                                    where="post",
                                    color=color,
                                    ls=style,
                                    label=f"{lab} (n={len(idx)})",
                                )
                        if j < 2:
                            ax.set_title(
                                f"({'abcd'[2 * row + j]}) "
                                + ["Prompt", "64-token endpoint"][j],
                                loc="left",
                                fontsize=10,
                            )
                            ax.xaxis.set_major_locator(MaxNLocator(4))
                            ax.set_ylim(-0.03, 1.03)
                            ax.set_yticks([0, 0.5, 1])
                            ax.set_xlabel("Centered SV1 score", fontsize=9)
                            if j == 0:
                                ax.set_ylabel(
                                    ("Final RMSNorm" if row == 0 else f"FFN {layer}")
                                    + "\nEmpirical CDF",
                                    fontsize=9,
                                )
                    label = "RMSNorm" if row == 0 else f"FFN {layer}"
                    table.writerow([model, label, len(ids), *values])
                    name = "DeepSeek (proxy)" if model == "DeepSeek" else model
                    line = (
                        " & ".join([name, label, *[f"{value:.3f}" for value in values]])
                        + " "
                        + r"\\"
                    )
                    assert line in paper, line
                    tex.append(line)
                axes[0, 0].legend(loc="lower right", fontsize=7, frameon=True)
    (out / "table5_rows.tex").write_text("\n".join(tex) + "\n")
    fig.savefig(out / "figure1.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "figure1.png", dpi=160)
    plt.close(fig)
    print("PASS: 24 manuscript AUCs; 16 ECDF panels;", out)


if __name__ == "__main__":
    main()
