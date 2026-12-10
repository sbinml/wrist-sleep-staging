"""트랙 B 학습 코드 검사 (docs/track_b/plan.md 10절). 백본별로 돌린다(12/3은 tcn).

torch가 없는 환경(트랙 A의 uv sync)에서는 건너뛴다. 실제 시퀀스 캐시가 필요한 검사는
data/track_b/seq_cache가 없으면 건너뛴다.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.common.labels import UNKNOWN  # noqa: E402
from src.track_b import data as D  # noqa: E402
from src.track_b.build_seq_cache import CH, seq_cache_dir  # noqa: E402
from src.track_b.models import SeqModel  # noqa: E402
from src.track_b.train import Config, fit, masked_ce, predict_probs, set_seed, to_tensors, train_fold  # noqa: E402

BACKBONES = ["tcn", "bilstm", "transformer"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
need_cache = pytest.mark.skipif(not (seq_cache_dir() / "meta.json").exists(), reason="시퀀스 캐시 없음")


def _fake_night(rng, n, subject="S", night=1, label_shift=0):
    x = rng.normal(size=(n, 6, 8)).astype(np.float32)
    x[..., CH["hr_obs"]] = 1.0
    x[..., CH["acc_obs"]] = (rng.random((n, 6)) > 0.1).astype(np.float32)
    lab = ((np.arange(n) // 20 + label_shift) % 5).astype(np.int8)
    lab[rng.random(n) < 0.05] = UNKNOWN
    nt = D.Night(subject, night, x, lab)
    nt.x[..., D.STD_CH] = np.where(D.std_obs_mask(nt.x), nt.x[..., D.STD_CH], 0.0)
    return nt


# ---------------------------------------------------------------- 표준화 누수

def test_standardizer_ignores_other_nights_and_missing_cells():
    rng = np.random.default_rng(0)
    train = [_fake_night(rng, 300, "A"), _fake_night(rng, 200, "B")]
    test = [_fake_night(rng, 250, "C")]
    s1 = D.Standardizer().fit(train)
    # 평가 피험자의 신호를 바꿔도 통계는 그대로(fit이 받은 밤만 쓴다)
    test[0].x[..., D.STD_CH] += 100.0
    s2 = D.Standardizer().fit(train)
    assert np.array_equal(s1.mean, s2.mean) and np.array_equal(s1.std, s2.std)
    # 결측 칸에 어떤 값이 있어도 통계에 들어가지 않는다
    m = D.std_obs_mask(train[0].x)
    train[0].x[..., D.STD_CH] = np.where(m, train[0].x[..., D.STD_CH], 1e6)
    s3 = D.Standardizer().fit(train)
    assert np.allclose(s1.mean, s3.mean) and np.allclose(s1.std, s3.std)
    # 표준화 뒤 결측 칸은 0, 관측 칸은 (x − mean) / std
    z = s3.apply(train[0].x)
    assert np.all(z[..., D.STD_CH][~m] == 0.0)
    assert np.allclose(z[..., D.STD_CH][m], ((train[0].x[..., D.STD_CH] - s3.mean) / s3.std)[m], atol=1e-5)
    # 밤의 첫 칸 dang은 관측 칸이어도 결측
    assert z[0, 0, CH["dang"]] == 0.0
    # 표준화하지 않는 채널(hr_z, obs)은 그대로
    for c in (CH["hr_z"], CH["hr_obs"], CH["acc_obs"]):
        assert np.array_equal(z[..., c], train[0].x[..., c])


@need_cache
def test_fold_standardizer_uses_train_subjects_only(monkeypatch):
    from src.common.split import get_split
    sp = get_split(0, val_frac=0.15, seed=0)
    nights = D.load_nights()
    used = []
    orig = D.Standardizer.fit
    monkeypatch.setattr(D.Standardizer, "fit", lambda self, ns: used.extend(ns) or orig(self, ns))
    monkeypatch.setattr("src.track_b.train.fit", lambda tr, va, std, cfg, device, log, **kw: (_Stub(), dict(
        train_subjects_seen=sorted({n.subject for n in tr}))))
    monkeypatch.setattr("src.track_b.train.predict_probs", lambda m, items, cfg, device, **kw: [
        np.full((len(y), cfg.k), 1 / cfg.k, np.float32) for _, y in items])
    train_fold(0, Config(), nights=nights, device=torch.device("cpu"))
    assert {n.subject for n in used} == set(sp.train)


class _Stub:
    pass


# ---------------------------------------------------------------- 패딩 불변

@pytest.mark.parametrize("backbone", BACKBONES)
def test_padding_invariance_exact_cpu(backbone):
    """CPU float64: 혼자 넣은 밤과, 더 긴 밤과 같이 넣은 밤의 예측이 같다."""
    torch.manual_seed(0)
    m = SeqModel(backbone, 8, 4).double().eval()
    a = torch.randn(1, 37, 6, 8, dtype=torch.float64)
    b = torch.randn(1, 500, 6, 8, dtype=torch.float64)
    alone = m(a, torch.ones(1, 37, dtype=torch.bool), torch.tensor([37]))
    X = torch.zeros(2, 500, 6, 8, dtype=torch.float64)
    X[0, :37], X[1] = a[0], b[0]
    X[0, 37:] = torch.randn(463, 6, 8, dtype=torch.float64) * 50  # 패딩 자리에 쓰레기 값
    mask = torch.arange(500)[None] < torch.tensor([37, 500])[:, None]
    batched = m(X, mask, torch.tensor([37, 500]))
    assert torch.allclose(alone[0], batched[0, :37], atol=1e-10, rtol=0)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_padding_invariance_device(backbone):
    """실제 학습 장치·정밀도(float32, TF32 끔)에서 pad_batch를 거친 경우. 수치 오차 범위 안에서 같다."""
    set_seed(0)
    m = SeqModel(backbone, 8, 4).to(DEV).eval()
    xs = [torch.randn(n, 6, 8, device=DEV) for n in (40, 1340, 700)]
    ys = [torch.zeros(n, dtype=torch.long, device=DEV) for n in (40, 1340, 700)]
    with torch.no_grad():
        X, _, mask, lengths = D.pad_batch(xs, ys)
        batched = m(X, mask, lengths)
        for j, x in enumerate(xs):
            alone = m(x[None], torch.ones(1, len(x), dtype=torch.bool, device=DEV), lengths[j:j + 1])
            assert torch.allclose(alone[0], batched[j, :len(x)], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- Unknown

def test_unknown_and_padding_excluded_from_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 10, 4, requires_grad=True)
    y = torch.randint(0, 4, (2, 10))
    y[0, 3] = y[1, 7] = UNKNOWN  # Unknown
    y[1, 8:] = UNKNOWN  # 패딩
    loss = masked_ce(logits, y)
    # Unknown·패딩 위치의 로짓을 바꿔도 손실이 같다
    l2 = logits.detach().clone()
    l2[0, 3] += 100
    l2[1, 7:] -= 50
    assert torch.allclose(loss, masked_ce(l2, y))
    loss.backward()
    assert logits.grad[0, 3].abs().sum() == 0 and logits.grad[1, 7:].abs().sum() == 0
    # 알려진 위치만의 평균과 같다
    ok = y != UNKNOWN
    ref = torch.nn.functional.cross_entropy(logits[ok], y[ok])
    assert torch.allclose(loss, ref)


def test_unknown_epochs_get_prediction_rows():
    rng = np.random.default_rng(1)
    nights = [_fake_night(rng, n, "A", i) for i, n in enumerate((50, 80))]
    nights[0].label[:10] = UNKNOWN
    cfg = Config(max_epochs=1)
    std = D.Standardizer().fit(nights)
    items = to_tensors(nights, std, cfg, DEV)
    assert (items[0][1][:10] == UNKNOWN).all()
    m = SeqModel("tcn", 8, 4).to(DEV)
    probs = predict_probs(m, items, cfg, DEV)
    assert [len(p) for p in probs] == [50, 80]
    assert np.allclose(probs[0].sum(1), 1, atol=1e-5)


# ---------------------------------------------------------------- 증강

@pytest.mark.parametrize("model,inp,on", [
    ("tcn", "both", True), ("tcn-s1", "both", True), ("tcn-wce", "both", True),
    ("tcn", "hr", False), ("tcn", "acc", False),
    ("tcn-noaug", "both", False), ("tcn-featA", "both", False),
])
def test_augment_switch(model, inp, on):
    assert Config(model=model, inp=inp).augment is on


def test_bundle_dropout_one_bundle_only():
    rng = np.random.default_rng(0)
    x = np.ones((1000, 6, 8), np.float32)
    seen = {"hr": 0, "acc": 0, None: 0}
    for _ in range(2000):
        out, info = D.bundle_dropout(x, rng)
        if info is None:
            assert np.array_equal(out, x)
            seen[None] += 1
            continue
        bundle, start, length = info
        seen[bundle] += 1
        assert 10 <= length <= 240
        zeroed = (out[start:start + length] == 0).all(axis=(0, 1))
        hr_gone = zeroed[D.HR_BUNDLE].all()
        acc_gone = zeroed[D.ACC_BUNDLE].all()
        assert hr_gone != acc_gone  # 정확히 한 묶음만
        changed = np.flatnonzero((out != x).any(axis=(1, 2)))
        assert changed.min() == start and changed.max() == start + length - 1
    assert 800 < seen[None] < 1200 and seen["hr"] > 400 and seen["acc"] > 400


def test_bundle_dropout_short_night():
    rng = np.random.default_rng(0)
    x = np.ones((5, 6, 8), np.float32)
    for _ in range(200):
        out, info = D.bundle_dropout(x, rng)
        if info:
            assert info[2] <= 5 and info[1] == 0


# ---------------------------------------------------------------- 과적합

@pytest.mark.parametrize("backbone", BACKBONES)
def test_overfit_two_nights(backbone):
    rng = np.random.default_rng(0)
    nights = [_fake_night(rng, 300, "A", 1), _fake_night(rng, 400, "B", 2, label_shift=2)]
    cfg = Config(model=f"{backbone}-noaug", max_epochs=300, warmup_epochs=5, patience=1000, batch_nights=2, k=5)
    std = D.Standardizer().fit(nights)
    _, info = fit(nights, nights, std, cfg, DEV, log=lambda *_: None)
    # 조기 종료는 검증 F1이 처음 최고가 된 시점의 가중치를 돌려주므로, 학습 손실은 기록에서 본다
    last = info["history"][-1]["train_loss"]
    assert last < 0.01, f"학습 손실 {last:.4f}"
    assert info["val_macro_f1"] > 0.99


# ---------------------------------------------------------------- 재현

@pytest.mark.parametrize("backbone", BACKBONES)
def test_reproducible_same_seed(backbone):
    rng = np.random.default_rng(0)
    nights = [_fake_night(rng, int(n), "A", i) for i, n in enumerate(rng.integers(100, 400, 6))]
    cfg = Config(model=backbone, max_epochs=3, batch_nights=3)  # 증강 켬: 난수 흐름까지 같아야 한다
    std = D.Standardizer().fit(nights[:4])
    out = []
    for _ in range(2):
        m, info = fit(nights[:4], nights[4:], std, cfg, DEV, log=lambda *_: None)
        p = predict_probs(m, to_tensors(nights[4:], std, cfg, DEV), cfg, DEV)
        out.append((np.concatenate(p), [h["train_loss"] for h in info["history"]]))
    assert np.array_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]


def test_set_seed_flags():
    set_seed(0)
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert torch.are_deterministic_algorithms_enabled()
    import os
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"


# ---------------------------------------------------------------- 분할

@need_cache
def test_split_subjects_and_prediction_rows():
    """fold 0을 1 epoch만: 학습에 실제로 쓴 피험자 == sp.train, 예측 행은 sp.test의 모든 epoch."""
    from src.common import io
    from src.common.split import get_split
    sp = get_split(0, val_frac=0.15, seed=0)
    pred, info, _ = train_fold(0, Config(max_epochs=1), log=lambda *_: None)
    assert info["train_subjects_seen"] == sorted(sp.train)
    assert info["split"] == sp.to_dict()
    idx = io.load_index()
    te = idx[idx.subject.isin(sp.test)]
    assert len(pred) == int(te.n_epoch.sum())
    assert set(pred.subject) == set(sp.test)
    assert not (set(pred.subject) & (set(sp.train) | set(sp.val)))
    assert pred.groupby(["subject", "night"]).epoch.max().sum() == int(te.n_epoch.sum())
