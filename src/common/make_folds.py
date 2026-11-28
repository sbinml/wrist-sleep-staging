"""피험자 단위 5-fold 배정 → data/folds.csv (subject, fold).

    uv run python -m src.common.make_folds

seed로 피험자 순서를 섞은 뒤, epoch 수가 많은 피험자부터 "피험자 수가 가장 적은 fold 중
epoch 합이 가장 작은 fold"에 넣는다. 그래서 fold당 피험자 수는 10/10/9/9/9로 고정되고
epoch 수도 고르게 맞춰진다.
"""
import argparse

import numpy as np
import pandas as pd

from src.common import io

N_FOLDS = 5
SEED = 20261128


def assign_folds(epochs_per_subject: pd.Series, n_folds=N_FOLDS, seed=SEED):
    rng = np.random.default_rng(seed)
    subjects = list(epochs_per_subject.index)
    rng.shuffle(subjects)
    # 섞은 순서를 동점 처리에 쓰고, epoch 수 내림차순으로 배정
    order = sorted(subjects, key=lambda s: -epochs_per_subject[s])
    count, total = [0] * n_folds, [0] * n_folds
    fold_of = {}
    for s in order:
        m = min(count)
        f = min((f for f in range(n_folds) if count[f] == m), key=lambda f: total[f])
        fold_of[s] = f
        count[f] += 1
        total[f] += int(epochs_per_subject[s])
    return pd.DataFrame({"subject": list(fold_of), "fold": list(fold_of.values())}).sort_values("subject")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(io.folds_path()))
    a = ap.parse_args()
    idx = io.load_index()
    eps = (idx.n_epoch - idx.n_unknown).groupby(idx.subject).sum()
    folds = assign_folds(eps)
    folds.to_csv(a.out, index=False)
    summary = folds.assign(epochs=folds.subject.map(eps)).groupby("fold").agg(subjects=("subject", "size"), epochs=("epochs", "sum"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
