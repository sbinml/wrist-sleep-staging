"""results/**/metrics.json 을 모아 결과표 하나로 만든다.

    uv run python -m src.common.summarize            → results/summary.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def collect(results_root="results"):
    rows = []
    for f in sorted(Path(results_root).glob("*/*/metrics.json")):
        m = json.loads(f.read_text())
        row = dict(track=m["track"], model=m["model"], input=m["input"], k=m["k"],
                   excluded="+".join(m.get("excluded_nights", [])),
                   macro_f1=m["macro_f1"], kappa=m["kappa"], accuracy=m["accuracy"],
                   subj_f1_mean=m["per_subject_macro_f1"]["mean"], subj_f1_std=m["per_subject_macro_f1"]["std"],
                   tst_bias_min=m["time_error"]["tst"]["bias_min"], tst_mae_min=m["time_error"]["tst"]["mae_min"])
        row.update({f"f1_{c}": v for c, v in m["f1_per_class"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    df = collect(a.results)
    out = Path(a.results) / "summary.csv"
    df.to_csv(out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
