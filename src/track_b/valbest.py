"""앙상블에 낼 트랙 B 예측 (docs/track_b/plan.md 7절).

    uv run python -m src.track_b.valbest
    → preds/track_b/valbest__both__4.parquet + .json

E1 seed 0의 세 모델 중 fold마다 그 fold의 검증 macro-F1이 가장 높은 모델을 골라,
그 모델의 평가 구간 예측을 이어 붙인다. 다시 학습하지 않는다.
검증 점수는 run.py가 설정 JSON의 folds[].val_macro_f1에 남긴 값이고, 평가 점수는 쓰지 않는다.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.preds import save_preds

PREDS = Path("preds/track_b")
CANDIDATES = ("tcn", "bilstm", "transformer")   # 동점이면 앞의 것


def pick_models(val_scores, order):
    """{모델: {fold: 검증 점수}} → fold별로 고른 모델 기록. 동점이면 order에서 앞선 모델."""
    folds = sorted(val_scores[order[0]])
    for name in order:
        if sorted(val_scores[name]) != folds:
            raise ValueError(f"{name}의 fold 목록이 다르다: {sorted(val_scores[name])} != {folds}")
    chosen = []
    for fold in folds:
        scores = {name: float(val_scores[name][fold]) for name in order}
        best = max(order, key=scores.__getitem__)
        chosen.append({"fold": int(fold), "model": best, "val_macro_f1": scores[best],
                       "candidate_val_macro_f1": scores})
    return chosen


def stitch(frames, chosen):
    """{모델: 예측 DataFrame}에서 fold마다 고른 모델의 평가 구간 행을 이어 붙인다."""
    parts = [frames[c["model"]].loc[lambda d, f=c["fold"]: d.fold == f] for c in chosen]
    out = pd.concat(parts, ignore_index=True)
    n = {len(df) for df in frames.values()}
    if len(n) != 1 or len(out) != n.pop():
        raise ValueError("이어 붙인 행 수가 원본과 다르다(fold 열 또는 후보 파일을 확인)")
    return out


def build(candidates=CANDIDATES, inp="both", k=4, preds=PREDS):
    configs = {m: json.loads((preds / f"{m}__{inp}__{k}.json").read_text()) for m in candidates}
    splits = configs[candidates[0]]["splits"]
    for m in candidates:
        if configs[m]["splits"] != splits:
            raise ValueError(f"{m}의 분할이 {candidates[0]}와 다르다")
    scores = {m: {f["fold"]: f["val_macro_f1"] for f in configs[m]["folds"]} for m in candidates}
    chosen = pick_models(scores, candidates)
    frames = {m: pd.read_parquet(preds / f"{m}__{inp}__{k}.parquet")
              for m in {c["model"] for c in chosen}}
    df = stitch(frames, chosen)
    config = {
        "selection": "fold마다 검증 macro-F1이 가장 높은 모델. 동점이면 candidate_order에서 앞선 모델.",
        "candidate_order": list(candidates),
        "fold_models": chosen,
        "seed": configs[candidates[0]]["seed"],
        "splits": splits,
    }
    return df, config


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default="both")
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    df, config = build(inp=a.input, k=a.k)
    path = save_preds(df, track="track_b", model="valbest", inp=a.input, k=a.k, config=config)
    for c in config["fold_models"]:
        print(f"fold {c['fold']}: {c['model']} (검증 macro-F1 {c['val_macro_f1']:.4f})")
    print(f"{path} ({len(df)}행)")


if __name__ == "__main__":
    main()
