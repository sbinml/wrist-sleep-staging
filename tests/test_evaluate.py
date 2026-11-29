"""평가 스크립트가 맞는 파일은 통과시키고, 틀린 파일은 각각 잡아내는지 검사한다."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.common import io
from src.common.evaluate import PredFileError, evaluate, validate
from src.common.labels import UNKNOWN, to_k
from src.common.preds import prob_cols, save_preds
from src.common.split import get_split

K = 4


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake")
    cache = root / "cache"
    subprocess.run([sys.executable, "-m", "src.common.make_fake_cache", "--out", str(cache), "--subjects", "6"],
                   check=True, capture_output=True)
    mp = pytest.MonkeyPatch()
    mp.setenv("WSS_CACHE", str(cache))
    mp.setenv("WSS_FOLDS", str(cache / "folds.csv"))
    yield root
    mp.undo()


def make_preds(kind="perfect", seed=0):
    lab = io.load_expert_labels()
    folds = io.load_folds().set_index("subject")["fold"]
    df = lab[["subject", "night", "epoch"]].copy()
    df["fold"] = df.subject.map(folds)
    df["y_true"] = to_k(lab.label_expert.to_numpy(), K)
    rng = np.random.default_rng(seed)
    if kind == "perfect":
        P = np.full((len(df), K), 0.0)
        y = df.y_true.to_numpy()
        P[np.arange(len(df)), np.where(y == UNKNOWN, 0, y)] = 1.0
    else:
        P = rng.dirichlet(np.ones(K), len(df))
    df[prob_cols(K)] = P
    return df


def good_config():
    return {"splits": [get_split(f).to_dict() for f in range(5)]}


def test_perfect(fake):
    path = save_preds(make_preds("perfect"), "t", "perfect", "both", K, good_config(), root=fake / "preds")
    m = evaluate(path, results_root=fake / "results", plots=True)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["kappa"] == pytest.approx(1.0)
    assert m["time_error"]["tst"]["mae_min"] == 0
    assert m["warnings"] == []
    assert (fake / "results" / "t" / "perfect__both__4" / "confusion.png").exists()


def test_random(fake):
    path = save_preds(make_preds("random"), "t", "random", "both", K, good_config(), root=fake / "preds")
    m = evaluate(path, results_root=fake / "results", plots=False)
    assert abs(m["kappa"]) < 0.05


def test_missing_row(fake):
    df = make_preds().iloc[1:]  # 행 하나 누락
    with pytest.raises(PredFileError, match="누락 1행"):
        validate(df, K, good_config())


def test_drop_unknown_rows_rejected(fake):
    df = make_preds()
    with pytest.raises(PredFileError, match="누락"):
        validate(df[df.y_true != UNKNOWN], K, good_config())


def test_duplicate_row(fake):
    df = make_preds()
    with pytest.raises(PredFileError, match="중복"):
        validate(pd.concat([df, df.iloc[:1]]), K, good_config())


def test_tampered_y_true(fake):
    df = make_preds()
    i = df.index[df.y_true == 1][0]
    df.loc[i, "y_true"] = 2
    with pytest.raises(PredFileError, match="y_true"):
        validate(df, K, good_config())


def test_wrong_fold(fake):
    df = make_preds()
    df.loc[df.subject == df.subject.iloc[0], "fold"] = (df.fold.iloc[0] + 1) % 5
    with pytest.raises(PredFileError, match="fold"):
        validate(df, K, good_config())


def test_leak_in_config(fake):
    cfg = good_config()
    cfg["splits"][0]["train"] = cfg["splits"][0]["train"] + cfg["splits"][0]["test"][:1]
    with pytest.raises(PredFileError, match="누수"):
        validate(make_preds(), K, cfg)


def test_bad_probs(fake):
    df = make_preds("random")
    df.loc[df.index[0], "p_0"] += 0.5
    with pytest.raises(PredFileError, match="확률"):
        validate(df, K, good_config())


def test_no_splits_warns(fake):
    assert validate(make_preds(), K, {}) != []


def test_json_fold_is_int(fake):
    path = save_preds(make_preds(), "t", "jsoncheck", "both", K, good_config(), root=fake / "preds")
    cfg = json.loads(path.with_suffix(".json").read_text())
    assert all(isinstance(s["fold"], int) for s in cfg["splits"])


def test_exclude_nights(fake):
    df = make_preds("random")
    s, n = df.subject.iloc[0], int(df.night.iloc[0])
    path = save_preds(df, "t", "excl", "both", K, good_config(), root=fake / "preds")
    full = evaluate(path, results_root=fake / "results", plots=False)
    ex = evaluate(path, results_root=fake / "results", plots=False, exclude_nights=[f"{s}/{n}"])
    n_night = int(((df.subject == s) & (df.night == n) & (df.y_true != UNKNOWN)).sum())
    assert ex["n_epochs"] == full["n_epochs"] - n_night
    assert ex["excluded_nights"] == [f"{s}/{n}"]
    assert (fake / "results" / "t" / f"excl__both__4__excl-{s}-{n}" / "metrics.json").exists()
    with pytest.raises(PredFileError, match="제외할 밤"):
        evaluate(path, results_root=fake / "results", plots=False, exclude_nights=["Nobody/1"])
    # 제외 옵션이 있어도 형식 검사는 전체 기준: 그 밤을 파일에서 빼면 거부
    with pytest.raises(PredFileError, match="누락"):
        validate(df[~((df.subject == s) & (df.night == n))], K, good_config())
