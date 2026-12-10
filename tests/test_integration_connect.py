"""연결 실험 검사 (docs/track_b/plan.md 7절, 10절). torch가 없으면 건너뛴다."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.common import io  # noqa: E402
from src.common.labels import UNKNOWN  # noqa: E402
from src.common.preds import KEY_COLS  # noqa: E402
from src.common.split import get_split  # noqa: E402
from src.integration import connect as C  # noqa: E402
from src.track_b.data import Night  # noqa: E402
from src.track_b.models import BACKBONES  # noqa: E402
from src.track_b.train import SPLIT_SEED, VAL_FRAC, fit, predict_probs, to_tensors, train_fold  # noqa: E402

need_table = pytest.mark.skipif(not (C.TABLE.exists() and (io.cache_dir() / "index.csv").exists()),
                                reason="특징 테이블 또는 캐시 없음")
NV = C.N_VALUE


def fake_night(rng, n, subject="S", night=1):
    """특징 7열. 값 열에는 NaN을 섞고, 표시 열은 0/1."""
    x = rng.normal(size=(n, len(C.FEATURE_COLS))).astype(np.float32)
    x[:, 0] += 60.0                       # hr_mean은 bpm 크기
    hr_miss, acc_miss = rng.random(n) < 0.1, rng.random(n) < 0.1
    x[hr_miss, :2] = np.nan
    x[acc_miss, 2:NV] = np.nan
    x[:, NV], x[:, NV + 1] = hr_miss, acc_miss
    lab = ((np.arange(n) // 20) % 5).astype(np.int8)
    lab[rng.random(n) < 0.05] = UNKNOWN
    return Night(subject, night, x, lab)


def _stub_training(monkeypatch):
    """학습과 예측을 대역으로 바꿔 train_fold의 분할·표준화·행 조립만 돌린다."""
    monkeypatch.setattr("src.track_b.train.fit", lambda tr, va, std, cfg, device, log, **kw: (
        _StubModel(), dict(train_subjects_seen=sorted({n.subject for n in tr}), best_epoch=0, val_macro_f1=0.0,
                           epochs_run=1, train_sec=0.0, steps_per_epoch=1, n_params=0, n_aug_nights=0)))
    monkeypatch.setattr("src.track_b.train.predict_probs", lambda m, items, cfg, device, **kw: [
        np.full((len(y), cfg.k), 1 / cfg.k, np.float32) for _, y in items])


class _StubModel:
    def state_dict(self):
        return {}


def _nights_for_all_subjects(rng, shift_outside=None):
    """folds.csv의 모든 피험자에 가짜 밤 하나씩. shift_outside에 없는 피험자는 값 열을 +100 한다."""
    nights = [fake_night(rng, 60, str(s)) for s in io.load_folds().subject]
    if shift_outside is not None:
        for nt in nights:
            if nt.subject not in shift_outside:
                nt.x[:, :NV] += 100.0
    return nights


def test_fold_standardizer_uses_train_subjects_only(monkeypatch):
    """연결 실험 경로(train_fold + FeatStandardizer)에서 통계가 sp.train으로만 계산된다.

    검증·평가 피험자의 값을 +100 해 두어, 한 명이라도 섞이면 통계가 달라진다.
    """
    sp = get_split(0, val_frac=VAL_FRAC, seed=SPLIT_SEED)
    nights = _nights_for_all_subjects(np.random.default_rng(0), shift_outside=set(sp.train))
    seen = []
    orig = C.FeatStandardizer.fit
    monkeypatch.setattr(C.FeatStandardizer, "fit", lambda self, ns: seen.extend(n.subject for n in ns) or orig(self, ns))
    _stub_training(monkeypatch)
    pred, info, _ = train_fold(0, C.make_config(), nights, torch.device("cpu"), make_std=C.FeatStandardizer,
                               build_model=C.build_model, select=C.select_all)
    assert set(seen) == set(sp.train)
    want = orig(C.FeatStandardizer(), [nt for nt in nights if nt.subject in set(sp.train)])
    got = info["standardizer"]
    for a in ("median", "mean", "std"):
        assert got[a] == getattr(want, a).tolist()
    # 양성 대조: 평가 피험자나 검증 피험자가 섞였다면 통계가 달라졌을 것이다
    for extra in (sp.test, sp.val):
        leaky = orig(C.FeatStandardizer(), [nt for nt in nights if nt.subject in set(sp.train) | set(extra)])
        assert not np.allclose(leaky.mean, want.mean) and not np.allclose(leaky.median, want.median)
    # 예측 행은 평가 피험자의 모든 epoch
    assert set(pred.subject) == set(sp.test)
    assert len(pred) == sum(nt.n_epoch for nt in nights if nt.subject in set(sp.test))


def test_run_passes_feature_pipeline_and_assembles_all_folds(monkeypatch, tmp_path):
    """run()이 fold마다 FeatStandardizer·FeatModel·select_all을 넘기고, 모든 fold의 행과 분할을 저장에 넘긴다."""
    nights = _nights_for_all_subjects(np.random.default_rng(1))
    calls, saved = [], {}
    real_train_fold = C.train_fold

    def spy(fold, cfg, nts, device, **kw):
        calls.append((fold, kw.get("make_std"), kw.get("build_model"), kw.get("select")))
        return real_train_fold(fold, cfg, nts, device, **kw)

    _stub_training(monkeypatch)
    monkeypatch.setattr(C, "train_fold", spy)
    monkeypatch.setattr(C, "CKPT_DIR", tmp_path / "ckpt")
    monkeypatch.setattr(C, "save_preds", lambda df, **kw: saved.update(df=df, **kw) or tmp_path / "out.parquet")
    table = tmp_path / "table.parquet"
    table.write_bytes(b"x")
    C.run(C.make_config(), table, nights=nights, log=lambda *_: None)

    folds = sorted(io.load_folds().fold.unique())
    assert [c[0] for c in calls] == [int(f) for f in folds]
    assert all(c[1:] == (C.FeatStandardizer, C.build_model, C.select_all) for c in calls)
    df, cfg = saved["df"], saved["config"]
    assert (saved["track"], saved["model"], saved["inp"], saved["k"]) == ("integration", "tcn-featA", "both", 4)
    assert len(df) == sum(nt.n_epoch for nt in nights) and not df.duplicated(KEY_COLS).any()
    fold_of = dict(zip(io.load_folds().subject.astype(str), io.load_folds().fold))
    assert (df.fold == df.subject.map(fold_of)).all()
    assert [s["fold"] for s in cfg["splits"]] == [int(f) for f in folds]
    assert all(s == get_split(s["fold"], val_frac=VAL_FRAC, seed=SPLIT_SEED).to_dict() for s in cfg["splits"])


def test_standardizer_fills_then_scales_and_keeps_flags():
    rng = np.random.default_rng(1)
    train = [fake_night(rng, 400, "A"), fake_night(rng, 300, "B")]
    std = C.FeatStandardizer().fit(train)
    x = train[0].x
    z = std.apply(x)
    assert z.shape == x.shape and z.dtype == np.float32 and np.isfinite(z).all()
    assert np.isnan(x[:, :NV]).any() and np.isnan(train[0].x[:, :NV]).any()   # 원본은 바뀌지 않는다
    v = x[:, :NV].astype(np.float64)
    nan = np.isnan(v)
    # NaN 자리는 학습 중앙값을 표준화한 값, 나머지는 (x − mean) / std
    want = (np.where(nan, std.median, v) - std.mean) / std.std
    assert np.allclose(z[:, :NV], want, atol=1e-5)
    # 채운 뒤의 학습 값 전체는 평균 0, 표준편차 1
    allz = np.concatenate([std.apply(nt.x)[:, :NV] for nt in train])
    assert np.allclose(allz.mean(0), 0, atol=1e-4) and np.allclose(allz.std(0), 1, atol=1e-4)
    # 결측 표시 열은 0/1 그대로
    assert np.array_equal(z[:, NV:], x[:, NV:])


@pytest.mark.parametrize("backbone", sorted(BACKBONES))
def test_model_padding_invariance_exact_cpu(backbone):
    """혼자 넣은 밤과, 더 긴 밤과 같이 넣은 밤의 예측이 같다(트랙 B 10절과 같은 검사)."""
    torch.manual_seed(0)
    F = len(C.FEATURE_COLS)
    m = C.FeatModel(backbone, F, 4).double().eval()
    a = torch.randn(1, 37, F, dtype=torch.float64)
    X = torch.zeros(2, 500, F, dtype=torch.float64)
    X[0, :37], X[1] = a[0], torch.randn(500, F, dtype=torch.float64)
    X[0, 37:] = torch.randn(463, F, dtype=torch.float64) * 50   # 패딩 자리에 쓰레기 값
    mask = torch.arange(500)[None] < torch.tensor([37, 500])[:, None]
    alone = m(a, torch.ones(1, 37, dtype=torch.bool), torch.tensor([37]))
    batched = m(X, mask, torch.tensor([37, 500]))
    assert torch.allclose(alone[0], batched[0, :37], atol=1e-10, rtol=0)


def test_model_uses_only_the_linear_encoder():
    m = C.FeatModel("tcn", len(C.FEATURE_COLS), 4)
    assert isinstance(m.encoder[0], torch.nn.Linear) and m.encoder[0].in_features == len(C.FEATURE_COLS)
    assert not any(isinstance(x, torch.nn.Conv1d) for x in m.encoder.modules())


def test_config_turns_augment_off_and_rejects_other_names():
    cfg = C.make_config("tcn-featA")
    assert cfg.augment is False and cfg.ctx is None and cfg.inp == "both" and cfg.seed == 0
    assert C.make_config("tcn-featA-s2").seed == 2
    with pytest.raises(ValueError, match="featA"):
        C.make_config("tcn")
    with pytest.raises(ValueError, match="밤 전체"):
        C.make_config("tcn-featA-ctx5")


def test_zero_control_feeds_zeros_but_records_train_statistics():
    assert C.std_class("tcn-featA") is C.FeatStandardizer and C.std_class("tcn-featA-s1") is C.FeatStandardizer
    assert C.std_class("tcn-featA-zero") is C.ZeroStandardizer
    cfg = C.make_config("tcn-featA-zero")
    assert cfg.augment is False and cfg.seed == 0
    rng = np.random.default_rng(5)
    train = [fake_night(rng, 200, "A"), fake_night(rng, 150, "B")]
    z, ref = C.ZeroStandardizer().fit(train), C.FeatStandardizer().fit(train)
    out = z.apply(train[0].x)
    assert out.shape == train[0].x.shape and out.dtype == np.float32 and not out.any()   # 표시 열까지 모두 0
    assert z.to_dict() == ref.to_dict()


def test_fit_runs_on_feature_nights_and_is_reproducible():
    rng = np.random.default_rng(2)
    tr = [fake_night(rng, 120, f"T{i}") for i in range(4)]
    va = [fake_night(rng, 90, "V")]
    std = C.FeatStandardizer().fit(tr)
    cfg = C.make_config("tcn-featA", max_epochs=3)
    dev = torch.device("cpu")
    probs = []
    for _ in range(2):
        model, info = fit(tr, va, std, cfg, dev, log=lambda *_: None, build_model=C.build_model, select=C.select_all)
        assert isinstance(model, C.FeatModel) and info["n_aug_nights"] == 0
        p = predict_probs(model, to_tensors(va, std, cfg, dev), cfg, dev, select=C.select_all)
        assert p[0].shape == (90, 4) and np.allclose(p[0].sum(1), 1, atol=1e-5)   # Unknown 위치에도 예측 행이 있다
        probs.append(p[0])
    assert np.array_equal(probs[0], probs[1])


@need_table
def test_feature_nights_match_cache():
    nights = C.load_feature_nights()
    idx = io.load_index()
    assert len(nights) == len(idx) and sum(nt.n_epoch for nt in nights) == int(idx.n_epoch.sum())
    nt = nights[0]
    assert nt.x.shape == (nt.n_epoch, len(C.FEATURE_COLS)) and nt.x.dtype == np.float32
    # 값이 NaN이면 그 묶음의 결측 표시가 1이다(각도 변화량만 표본 1개인 epoch에서 예외가 있다)
    for nt in nights[:20]:
        assert not (np.isnan(nt.x[:, 0]) & (nt.x[:, NV] == 0)).any()
        assert not (np.isnan(nt.x[:, 2]) & (nt.x[:, NV + 1] == 0)).any()


# ---------------------------------------------------------------- 특징 테이블 읽기 (작은 가짜 캐시)

SPEC = {("A", 1): 5, ("A", 2): 3, ("B", 1): 4}


def _tiny_cache(tmp_path, monkeypatch, spec=SPEC):
    rng = np.random.default_rng(3)
    labels = {}
    for (s, n), ne in spec.items():
        (tmp_path / s).mkdir(exist_ok=True)
        labels[s, n] = rng.integers(0, 5, ne).astype(np.int8)
        np.savez(tmp_path / s / f"{n}.npz", label_expert=labels[s, n])
    pd.DataFrame([dict(subject=s, night=n, n_epoch=ne) for (s, n), ne in spec.items()]).to_csv(
        tmp_path / "index.csv", index=False)
    monkeypatch.setenv("WSS_CACHE", str(tmp_path))
    return labels


def _tiny_table(spec=SPEC):
    rows = [dict(subject=s, night=n, epoch=e) for (s, n), ne in spec.items() for e in range(1, ne + 1)]
    df = pd.DataFrame(rows)
    for j, c in enumerate(C.VALUE_COLS):
        df[c] = (np.arange(len(df)) + 100.0 * (j + 1)).astype(np.float32)   # 열마다 다른 값
    df[C.FLAG_COLS[0]] = np.float32(0)
    df[C.FLAG_COLS[1]] = (np.arange(len(df)) % 2).astype(np.float32)
    return df


def _write(df, tmp_path):
    path = tmp_path / "table.parquet"
    df.to_parquet(path, index=False)
    return path


def test_load_feature_nights_orders_rows_and_columns(tmp_path, monkeypatch):
    labels = _tiny_cache(tmp_path, monkeypatch)
    df = _tiny_table()
    shuffled = df.sample(frac=1, random_state=0)[list(reversed(df.columns))]   # 행과 열 순서를 모두 바꾼다
    nights = C.load_feature_nights(_write(shuffled, tmp_path))
    assert [(nt.subject, nt.night) for nt in nights] == list(SPEC)
    for nt in nights:
        g = df[(df.subject == nt.subject) & (df.night == nt.night)].sort_values("epoch")
        assert np.array_equal(nt.x, g[C.FEATURE_COLS].to_numpy(np.float32))    # 값 5열 + 표시 2열, 이름 순서대로
        assert np.array_equal(nt.label, labels[nt.subject, nt.night])


@pytest.mark.parametrize("change,match", [
    (lambda d: d.iloc[1:], "epoch"),                                               # 행 하나 빠짐
    (lambda d: d[~((d.subject == "B") & (d.night == 1))], "epoch"),                # 밤 하나 통째로 빠짐
    (lambda d: pd.concat([d, d.iloc[:2].assign(subject="Z")]), "캐시에 없는 행"),   # 캐시에 없는 밤
    (lambda d: d.assign(epoch=d.epoch + 1), "epoch"),                              # epoch 번호가 밀림
    (lambda d: d.assign(acc_missing=d.acc_missing * 0.5), "0/1"),                  # 표시 열이 0/1이 아님
    (lambda d: d.drop(columns="hr_std"), "빠진 열"),
])
def test_load_feature_nights_rejects_bad_tables(tmp_path, monkeypatch, change, match):
    _tiny_cache(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=match):
        C.load_feature_nights(_write(change(_tiny_table()), tmp_path))
