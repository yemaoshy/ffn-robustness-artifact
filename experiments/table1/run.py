"""Export development-cohort accounting and verify manuscript Table 1."""

import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
FEATURES = {
    "DeepSeek": "$F_{28}+D_{28}$",
    "OLMo": "$F_5$",
    "Qwen": "$F_{11}$",
    "Skywork": "$F_{27}+D_{27}$",
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
if not __debug__:
    raise RuntimeError("Run without -O")
parent = PACKAGE / "outputs/table1"
parent.mkdir(parents=True, exist_ok=True)
out = args.out or Path(tempfile.mkdtemp(dir=parent, prefix="run-"))
if args.out:
    out.mkdir(parents=True)
ledger = json.loads((HERE / "cohorts.json").read_bytes())
paper = (PACKAGE / "manuscript/body_en.tex").read_text()
lines = []
with (
    (out / "table1.csv").open("x", newline="") as f,
    (out / "excluded.csv").open("x", newline="") as ex,
):
    table, excluded = csv.writer(f), csv.writer(ex)
    table.writerow(
        [
            "model",
            "labeled_rows",
            "originals",
            "robust",
            "nonrobust",
            "null",
            "fixed_features",
        ]
    )
    excluded.writerow(["model", "row", "original"])
    for m, feature in FEATURES.items():
        data = json.loads(
            gzip.decompress((HERE.parent / f"h2_table/inputs/{m}.json.gz").read_bytes())
        )
        rows = ledger[m]
        assert len(rows) == len({r[0] for r in rows}) and all(
            r[2] is None or type(r[2]) is bool for r in rows
        )
        kept = {i: (o, y) for i, o, y in rows if y is not None}
        orig = data["groups" if m == "DeepSeek" else "ids"]
        assert kept == dict(
            zip(data["ids"], zip(orig, data["labels"], strict=True), strict=True)
        )
        n, unique = len(kept), len(set(o for o, _ in kept.values()))
        pos, null = sum(y for _, y in kept.values()), len(rows) - n
        table.writerow([m, n, unique, pos, n - pos, null, feature])
        excluded.writerows((m, i, o) for i, o, y in rows if y is None)
        line = f"{m} & {n}/{unique} & {pos}/{n - pos} & {null} & {feature} " + r"\\"
        assert line in paper, line
        lines.append(line)
(out / "table1_rows.tex").write_text("\n".join(lines) + "\n")
print("PASS: four manuscript rows;", out)
