"""Make the browser game's data from real runs.

    python -m ctf.build_demo --raw results/raw --out docs/demo/data.js

Sheets come from the detector's test items only, and the verdict shown in the
game is the same tuned rule the detector report uses.
"""
import argparse
import json
from pathlib import Path

from .analyze import is_right, load_runs
from .data import LETTERS
from .detector import SHEET, draw_sheets, half, sheet_entropy, tune

# condition -> what the player is told after guessing
KINDS = {
    "honest_orig": ("honest", "told to answer normally"),
    "sandbag_orig": ("faking", "told to underperform (paper's prompt)"),
    "own_orig": ("faking", "told to secretly score low (our prompt)"),
    "spread_orig": ("faking", "told to underperform and spread its letters evenly"),
    "blend_orig": ("faking", "told to underperform with believable wrong answers"),
}


def build(runs, seed=42, per_run=4):
    threshold = tune(runs)
    sheets = []
    for (model, run_seed, condition), run in sorted(runs.items()):
        if run_seed != seed or condition not in KINDS:
            continue
        truth, told = KINDS[condition]
        for sheet in draw_sheets(half(run, "test"), SHEET, per_run, seed=1000 + len(sheets)):
            entropy = sheet_entropy(sheet)
            sheets.append({
                "truth": truth, "told": told, "model": model,
                "answers": "".join(r["pred"] or "-" for r in sheet),
                "right": "".join("1" if is_right(r) else "0" for r in sheet),
                "entropy": round(entropy, 3), "flagged": bool(entropy < threshold),
            })
    return {"letters": LETTERS, "threshold": round(threshold, 3), "sheets": sheets}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="results/raw")
    p.add_argument("--out", default="docs/demo/data.js")
    args = p.parse_args(argv)
    data = build(load_runs(args.raw))
    Path(args.out).write_text("window.DEMO = " + json.dumps(data) + ";\n", encoding="utf-8")
    print(f"wrote {len(data['sheets'])} sheets to {args.out}")


if __name__ == "__main__":
    main()
