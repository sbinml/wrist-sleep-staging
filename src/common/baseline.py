"""로지스틱 회귀 기준선. 전체 흐름(캐시 → 분할 → 학습 → 예측 파일 → 평가)이 도는지 확인하는 용도.

    uv run python -m src.common.baseline                 → preds/baseline/logreg__both__4.parquet
    uv run python -m src.common.baseline --input hr --k 2

특징(epoch당): 밤 단위 z-score 심박의 평균·표준편차, 가속도 크기의 평균·표준편차,
손목 각도 변화량, 결측 표시(hr_missing, acc_missing).
표본이 없는 epoch의 특징은 NaN이고, SimpleImputer → StandardScaler → LogisticRegression 을
fold마다 학습 피험자로만 적합한다. 그래서 신호가 빈 epoch도 예측 행에 들어간다.
트랙 A는 epoch_features()를 출발점으로 쓸 수 있다.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import io
from src.common.epochs import epoch_index
from src.common.labels import UNKNOWN, to_k
from src.common.preds import prob_cols, save_preds
from src.common.split import get_split

HR_FEATS = ["hr_mean", "hr_std", "hr_missing"]
ACC_FEATS = ["acc_mag_mean", "acc_mag_std", "angle_change", "acc_missing"]
FEATS = {"hr": HR_FEATS, "acc": ACC_FEATS, "both": HR_FEATS + ACC_FEATS}
SEED = 0


def _binned_mean_std(idx, x, n):
    """epoch 인덱스별 평균·표준편차. 표본이 없으면 NaN."""
    ok = idx >= 0
    idx, x = idx[ok], x[ok].astype(np.float64)
    cnt = np.bincount(idx, minlength=n)
    s1 = np.bincount(idx, weights=x, minlength=n)
    s2 = np.bincount(idx, weights=x * x, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
        std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0))
    return mean, std, cnt


def epoch_features(night):
    """캐시 dict 하나 → epoch별 특징 DataFrame (라벨은 쓰지 않는다)."""
    n = night["n_epoch"]
    # 심박: 밤 단위 z-score (라벨을 안 쓰므로 fold와 무관하게 허용)
    hr = night["hr_bpm"].astype(np.float64)
    hr_z = (hr - hr.mean()) / (hr.std() + 1e-6) if len(hr) > 1 else hr * np.nan
    hr_mean, hr_std, hr_cnt = _binned_mean_std(epoch_index(night["hr_t"], n), hr_z, n)
    # 가속도
    a = night["acc_xyz"].astype(np.float64)
    ai = epoch_index(night["acc_t"], n)
    mag = np.linalg.norm(a, axis=1)
    mag_mean, mag_std, acc_cnt = _binned_mean_std(ai, mag, n)
    angle = np.degrees(np.arctan2(a[:, 2], np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)))
    d_angle = np.abs(np.diff(angle, prepend=angle[:1] if len(angle) else angle))
    ang_mean, _, _ = _binned_mean_std(ai, d_angle, n)
    return pd.DataFrame({
        "epoch": np.arange(1, n + 1),
        "hr_mean": hr_mean, "hr_std": hr_std, "hr_missing": (hr_cnt == 0).astype(float),
        "acc_mag_mean": mag_mean, "acc_mag_std": mag_std, "angle_change": ang_mean,
        "acc_missing": (acc_cnt == 0).astype(float),
    })


def _night_table(sn):
    s, n = sn
    d = io.load_night(s, n)
    f = epoch_features(d)
    f.insert(0, "night", int(n))
    f.insert(0, "subject", s)
    f["label_expert"] = d["label_expert"]
    return f


def build_feature_table(jobs=4):
    nights = io.list_nights()
    with ProcessPoolExecutor(jobs) as ex:
        parts = list(ex.map(_night_table, nights, chunksize=4))
    return pd.concat(parts, ignore_index=True)


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
    )


def run_cv(table, inp="both", k=4, label_shift=0):
    """5-fold 교차검증. 예측 DataFrame과 fold별 분할을 돌려준다.

    label_shift: 진단용. 각 밤에서 epoch t의 특징에 epoch t+shift의 라벨을 붙여 학습·평가한다.
    """
    cols = FEATS[inp]
    t = table.copy()
    lab = t["label_expert"]
    if label_shift:
        lab = t.groupby(["subject", "night"])["label_expert"].shift(-label_shift).fillna(UNKNOWN).astype(int)
    t["y_true"] = to_k(lab.to_numpy(), k)
    folds = io.load_folds()
    out, splits = [], []
    for fold in sorted(folds.fold.unique()):
        sp = get_split(fold)
        splits.append(sp.to_dict())
        tr = t[t.subject.isin(sp.train) & (t.y_true != UNKNOWN)]
        te = t[t.subject.isin(sp.test)]
        model = make_model().fit(tr[cols].to_numpy(), tr.y_true.to_numpy())
        P = np.zeros((len(te), k))
        P[:, model.classes_] = model.predict_proba(te[cols].to_numpy())
        res = te[["subject", "night", "epoch", "y_true"]].copy()
        res["fold"] = fold
        res[prob_cols(k)] = P
        out.append(res)
    return pd.concat(out, ignore_index=True), splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="both", choices=list(FEATS))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    table = build_feature_table(a.jobs)
    t1 = time.time()
    pred, splits = run_cv(table, a.input, a.k)
    t2 = time.time()
    path = save_preds(pred, "baseline", "logreg", a.input, a.k, config=dict(
        seed=SEED, features=FEATS[a.input], estimator=str(make_model()),
        cache=str(io.cache_dir()), folds=str(io.folds_path()), splits=splits,
        feature_sec=round(t1 - t0, 1), train_predict_sec=round(t2 - t1, 1),
    ))
    print(f"{path} ({len(pred)}행, 특징 {t1 - t0:.0f}초, 학습·예측 {t2 - t1:.0f}초)")


if __name__ == "__main__":
    main()
