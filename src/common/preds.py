"""예측 파일 쓰기. 두 트랙 모두 이 함수로 저장하면 형식이 맞는다.

    from src.common.preds import save_preds
    save_preds(df, track="features", model="lgbm", inp="both", k=4,
               config={"seed": 0, "splits": [sp.to_dict() for sp in splits], ...})

df 열: subject, night, epoch, fold, y_true, p_0 … p_{K-1}
파일:  preds/{track}/{model}__{inp}__{k}.parquet  +  같은 이름의 .json(설정)
설정의 "splits"에 fold마다 get_split(...).to_dict()를 넣으면 평가 스크립트가 누수를 검사한다.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

INPUTS = ("hr", "acc", "both")
KS = (2, 3, 4, 5)
KEY_COLS = ["subject", "night", "epoch"]


def prob_cols(k):
    return [f"p_{i}" for i in range(k)]


def pred_path(track, model, inp, k, root="preds"):
    if inp not in INPUTS:
        raise ValueError(f"입력 이름은 {INPUTS} 중 하나: {inp}")
    if k not in KS:
        raise ValueError(f"K는 {KS} 중 하나: {k}")
    if "__" in model:
        raise ValueError("모델 이름에 '__'를 쓰지 않는다")
    return Path(root) / track / f"{model}__{inp}__{k}.parquet"


def parse_pred_name(path):
    """'logreg__both__4.parquet' → ('logreg', 'both', 4)"""
    model, inp, k = Path(path).stem.split("__")
    return model, inp, int(k)


def save_preds(df, track, model, inp, k, config=None, root="preds"):
    path = pred_path(track, model, inp, k, root)
    cols = KEY_COLS + ["fold", "y_true"] + prob_cols(k)
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"빠진 열: {sorted(missing)}")
    out = df[cols].copy()
    out["night"] = out["night"].astype(np.int16)
    out["epoch"] = out["epoch"].astype(np.int32)
    out["fold"] = out["fold"].astype(np.int8)
    out["y_true"] = out["y_true"].astype(np.int8)
    out[prob_cols(k)] = out[prob_cols(k)].astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.sort_values(KEY_COLS).to_parquet(path, index=False)
    cfg = dict(config or {})
    cfg.update(track=track, model=model, input=inp, k=k, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.with_suffix(".json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=_jsonable))
    return path


def _jsonable(o):
    """numpy 스칼라·배열을 JSON 기본형으로. 문자열로 바꿔 버리면 fold 비교가 틀어진다."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"JSON으로 바꿀 수 없는 값: {type(o)}")
