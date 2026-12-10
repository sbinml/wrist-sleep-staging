"""두 트랙 예측의 확률 평균 앙상블 (docs/common/plan.md 4.4절, docs/track_b/plan.md 7절).

    uv run python -m src.integration.ensemble
    → preds/integration/avg__both__4.parquet + .json

입력은 각 트랙이 fold별 검증 점수로 고른 예측 파일이다.
    preds/track_a/features-valbest__both__4.parquet
    preds/track_b/valbest__both__4.parquet        (uv run python -m src.track_b.valbest)

가중치 없는 단순 평균이다. 평가 점수를 보고 정하는 값이 없다.
두 파일은 (subject, night, epoch)로 맞추고, y_true·fold·분할이 같을 때만 합친다.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.preds import KEY_COLS, parse_pred_name, prob_cols, save_preds

SOURCES = (
    Path("preds/track_a/features-valbest__both__4.parquet"),
    Path("preds/track_b/valbest__both__4.parquet"),
)


def average_probs(frames, k):
    """예측 DataFrame 여러 개 → 확률을 단순 평균한 DataFrame.

    행 순서가 달라도 키로 맞춘다. 키 집합, y_true, fold가 하나라도 다르면 거부한다.
    """
    if len(frames) < 2:
        raise ValueError("예측 파일이 둘 이상 있어야 한다")
    P = prob_cols(k)
    base = frames[0][KEY_COLS + ["fold", "y_true"]].copy()
    base["night"] = base["night"].astype(int)
    base["epoch"] = base["epoch"].astype(int)
    if base.duplicated(KEY_COLS).any():
        raise ValueError("0번 파일에 (subject, night, epoch) 중복이 있다")
    total = np.zeros((len(base), k))
    for i, df in enumerate(frames):
        d = df[KEY_COLS + ["fold", "y_true"] + P].astype({"night": int, "epoch": int})
        if d.duplicated(KEY_COLS).any():
            raise ValueError(f"{i}번 파일에 (subject, night, epoch) 중복이 있다")
        m = base.merge(d, on=KEY_COLS, how="left", suffixes=("", "_src"), validate="one_to_one")
        if len(d) != len(base) or m[P[0]].isna().any():
            raise ValueError(f"{i}번 파일의 키 집합이 0번 파일과 다르다")
        if (m["y_true"].to_numpy() != m["y_true_src"].to_numpy()).any():
            raise ValueError(f"{i}번 파일의 y_true가 0번 파일과 다르다")
        if (m["fold"].to_numpy() != m["fold_src"].to_numpy()).any():
            raise ValueError(f"{i}번 파일의 fold가 0번 파일과 다르다")
        total += m[P].to_numpy(np.float64)
    out = base.copy()
    out[P] = total / len(frames)
    return out


def same_splits(configs):
    """설정 JSON들의 splits가 모두 같으면 그 splits를 돌려준다. 다르면 거부한다."""
    def norm(splits):
        return sorted((int(s["fold"]), tuple(sorted(s["train"])), tuple(sorted(s.get("val", []))),
                       tuple(sorted(s["test"]))) for s in splits)
    first = configs[0].get("splits")
    if not first:
        raise ValueError("0번 설정 JSON에 splits가 없다")
    for i, c in enumerate(configs[1:], 1):
        if not c.get("splits") or norm(c["splits"]) != norm(first):
            raise ValueError(f"{i}번 파일의 분할이 0번 파일과 다르다. 같은 분할로 낸 예측만 합친다")
    return first


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build(sources=SOURCES):
    sources = [Path(p) for p in sources]
    names = [parse_pred_name(p) for p in sources]
    inp, k = names[0][1], names[0][2]
    if any((n[1], n[2]) != (inp, k) for n in names):
        raise ValueError(f"입력과 클래스 수가 같은 파일만 합친다: {[p.name for p in sources]}")
    configs = [json.loads(p.with_suffix(".json").read_text()) for p in sources]
    splits = same_splits(configs)
    df = average_probs([pd.read_parquet(p) for p in sources], k)
    config = {
        "method": "확률의 단순 평균(가중치 없음)",
        "sources": [{
            "file": str(p), "track": p.parent.name, "model": n[0], "sha256": sha256(p),
            "fold_models": [{"fold": f["fold"], "model": f["model"]} for f in c.get("fold_models", [])],
        } for p, n, c in zip(sources, names, configs)],
        "splits": splits,
    }
    return df, config, inp, k


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sources", nargs="*", default=[str(p) for p in SOURCES], help="합칠 예측 파일(.parquet)")
    ap.add_argument("--model", default="avg", help="저장할 모델 이름")
    a = ap.parse_args()
    df, config, inp, k = build(a.sources)
    path = save_preds(df, track="integration", model=a.model, inp=inp, k=k, config=config)
    for s in config["sources"]:
        print(f"  {s['file']}")
    print(f"{path} ({len(df)}행)")


if __name__ == "__main__":
    main()
