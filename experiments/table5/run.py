"""Refit all Table 5 methods and reproduce the published appendix table."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]


def render_table(out):
    with (out / "intervals/summary_with_intervals.csv").open(newline="") as f:
        rows = {(row["model"], row["method"]): row for row in csv.DictReader(f)}
    used = set()

    def interval(match):
        model, method, metric = match.group(1).split(":")
        row = rows[model, method]
        used.add((model, method, metric))
        low, high = (100 * float(row[f"{metric}_{side}"]) for side in ("low", "high"))
        return f"[{low:.1f}, {high:.1f}]"

    template = (HERE / "surface_controls_full.tex.in").read_text(encoding="utf8")
    table, count = re.subn(r"\{\{([^{}]+:[^{}]+:[^{}]+)\}\}", interval, template)
    assert count == len(used) == 88 and len(rows) == 44
    data = table.encode("utf8")
    digest = hashlib.sha256(data).hexdigest()
    expected = (HERE / "published.sha256").read_text().strip()
    if digest != expected:
        raise ValueError(
            f"Generated Table 5 differs from the published table: SHA-256 {digest}"
        )
    (out / "surface_controls_full.tex").write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument('--inputs', type=Path, help='Directory produced by from_weights/run.py')
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled (omit -O).")
    if args.out is None:
        parent = PACKAGE / "outputs/table5"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    else:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONOPTIMIZE": "0"}
    for step in ("refit.py", "intervals.py"):
        subprocess.run(
            [sys.executable, "-B", str(HERE / step), "--out", str(out), *(['--inputs', str(args.inputs)] if step == 'refit.py' and args.inputs else [])],
            check=True,
            env=env,
        )
    render_table(out)
    print(f"PASS: 88 published intervals; {out}")


if __name__ == "__main__":
    main()
