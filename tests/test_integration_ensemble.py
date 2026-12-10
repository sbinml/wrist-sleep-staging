"""앙상블과 valbest 선택 검사 (docs/common/plan.md 4.4절, docs/track_b/plan.md 7절)."""
import numpy as np
import pandas as pd
import pytest

from src.common.preds import KEY_COLS, prob_cols
from src.integration.ensemble import average_probs, same_splits
from src.track_b.valbest import pick_models, stitch

K = 4
P = prob_cols(K)


def make_frame(seed, n_subj=3, n_epoch=5):
    rng = np.random.default_rng(seed)
    rows = [(f"S{s}", 1, e, s % 2, (s + e) % K) for s in range(n_subj) for e in range(1, n_epoch + 1)]
    df = pd.DataFrame(rows, columns=KEY_COLS + ["fold", "y_true"])
    df[P] = rng.dirichlet(np.ones(K), len(df)).astype(np.float32)
    return df


def test_average_is_mean_and_sums_to_one():
    a, b = make_frame(0), make_frame(1)
    out = average_probs([a, b], K)
    assert np.allclose(out[P].to_numpy(), (a[P].to_numpy(np.float64) + b[P].to_numpy(np.float64)) / 2)
    assert np.allclose(out[P].sum(axis=1), 1, atol=1e-6)
    assert (out[KEY_COLS + ["fold", "y_true"]].to_numpy() == a[KEY_COLS + ["fold", "y_true"]].to_numpy()).all()


def test_average_aligns_by_key_not_row_order():
    a, b = make_frame(0), make_frame(1)
    shuffled = b.sample(frac=1, random_state=0).reset_index(drop=True)
    assert np.allclose(average_probs([a, shuffled], K)[P], average_probs([a, b], K)[P])


def test_average_of_identical_files_is_unchanged():
    a = make_frame(0)
    assert np.allclose(average_probs([a, a.copy()], K)[P], a[P])


@pytest.mark.parametrize("break_it, msg", [
    (lambda d: d.iloc[:-1], "키 집합"),
    (lambda d: d.assign(epoch=d.epoch.where(d.index != 0, 99)), "키 집합"),
    (lambda d: d.assign(y_true=d.y_true.where(d.index != 0, (d.y_true + 1) % K)), "y_true"),
    (lambda d: d.assign(fold=d.fold.where(d.index != 0, 1 - d.fold)), "fold"),
    (lambda d: pd.concat([d, d.iloc[:1]], ignore_index=True), "중복"),
])
def test_average_rejects_mismatch(break_it, msg):
    a, b = make_frame(0), make_frame(1)
    with pytest.raises(ValueError, match=msg):
        average_probs([a, break_it(b)], K)


def test_same_splits():
    s = [{"fold": 0, "train": ["a", "b"], "val": ["c"], "test": ["d"]},
         {"fold": 1, "train": ["c", "d"], "val": ["a"], "test": ["b"]}]
    reordered = [dict(s[1], train=["d", "c"]), s[0]]
    assert same_splits([{"splits": s}, {"splits": reordered}]) == s
    moved = [dict(s[0], train=["a"], val=["b", "c"]), s[1]]
    with pytest.raises(ValueError, match="분할"):
        same_splits([{"splits": s}, {"splits": moved}])
    with pytest.raises(ValueError, match="분할"):
        same_splits([{"splits": s}, {}])


def test_pick_models_by_val_score_with_tie_to_first():
    scores = {"tcn": {0: 0.6, 1: 0.5, 2: 0.7}, "bilstm": {0: 0.7, 1: 0.5, 2: 0.1}}
    chosen = pick_models(scores, ("tcn", "bilstm"))
    assert [c["model"] for c in chosen] == ["bilstm", "tcn", "tcn"]   # fold 1은 동점 → 앞선 tcn
    assert chosen[0]["val_macro_f1"] == 0.7 and chosen[0]["candidate_val_macro_f1"] == {"tcn": 0.6, "bilstm": 0.7}
    with pytest.raises(ValueError, match="fold 목록"):
        pick_models({"tcn": {0: 0.6}, "bilstm": {0: 0.7, 1: 0.5}}, ("tcn", "bilstm"))


def test_stitch_takes_each_fold_from_its_chosen_model():
    a, b = make_frame(0), make_frame(1)
    chosen = [{"fold": 0, "model": "a"}, {"fold": 1, "model": "b"}]
    out = stitch({"a": a, "b": b}, chosen).sort_values(KEY_COLS, ignore_index=True)
    want = pd.concat([a[a.fold == 0], b[b.fold == 1]]).sort_values(KEY_COLS, ignore_index=True)
    assert len(out) == len(a) and np.array_equal(out[P].to_numpy(), want[P].to_numpy())
    with pytest.raises(ValueError, match="행 수"):
        stitch({"a": a, "b": b.assign(fold=0)}, chosen)
