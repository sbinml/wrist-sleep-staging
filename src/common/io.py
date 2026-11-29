"""캐시 읽기. 경로는 환경변수로 바꿀 수 있다(가짜 캐시로 개발할 때).

    WSS_CACHE  캐시 디렉터리 (기본 data/cache)
    WSS_FOLDS  fold 파일     (기본 data/folds.csv)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_KEYS = ("rec_start", "hr_t", "hr_bpm", "acc_t", "acc_xyz", "label_expert", "label_auto")


def cache_dir():
    return Path(os.environ.get("WSS_CACHE", "data/cache"))


def folds_path():
    return Path(os.environ.get("WSS_FOLDS", "data/folds.csv"))


def load_index():
    """밤마다 한 줄인 index.csv. subject, night, n_epoch, auto_ok 등."""
    return pd.read_csv(cache_dir() / "index.csv")


def list_nights():
    """(subject, night) 목록."""
    idx = load_index()
    return list(zip(idx["subject"], idx["night"]))


def load_night(subject, night):
    """밤 하나의 캐시를 dict로. 라벨 길이 len(label_expert)가 n_epoch다."""
    with np.load(cache_dir() / subject / f"{int(night)}.npz") as z:
        d = {k: z[k] for k in CACHE_KEYS}
    d["rec_start"] = float(d["rec_start"])
    d["n_epoch"] = len(d["label_expert"])
    return d


def load_folds():
    """subject → fold 의 DataFrame."""
    return pd.read_csv(folds_path())


def expected_keys():
    """예측 파일이 담아야 하는 (subject, night, epoch) 전체. epoch는 1부터."""
    idx = load_index()
    parts = [
        pd.DataFrame({"subject": s, "night": int(n), "epoch": np.arange(1, int(e) + 1)})
        for s, n, e in zip(idx["subject"], idx["night"], idx["n_epoch"])
    ]
    return pd.concat(parts, ignore_index=True)


def load_expert_labels():
    """(subject, night, epoch, label_expert) 전체. npz에서 라벨 배열만 읽는다."""
    parts = []
    for s, n in list_nights():
        with np.load(cache_dir() / s / f"{int(n)}.npz") as z:
            lab = z["label_expert"]
        parts.append(pd.DataFrame({"subject": s, "night": int(n), "epoch": np.arange(1, len(lab) + 1), "label_expert": lab}))
    return pd.concat(parts, ignore_index=True)
