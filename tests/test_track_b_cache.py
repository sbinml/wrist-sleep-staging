"""시퀀스 캐시의 합성 신호 테스트 (docs/track_b/plan.md 2.5절)."""
import numpy as np
import pytest

from src.track_b.build_seq_cache import (
    ACT_EPS, CH, acc_channels, bin_index, dang_mask, hr_channels, night_to_seq,
)


def _acc_block(t0, n, xyz=(0.0, 0.0, 1.0), dt=0.01):
    t = t0 + dt * np.arange(n)
    return t, np.tile(np.asarray(xyz, np.float32), (n, 1))


def _cat(*blocks):
    t = np.concatenate([b[0] for b in blocks])
    a = np.concatenate([b[1] for b in blocks])
    o = np.argsort(t, kind="stable")
    return t[o], a[o]


# ---------------------------------------------------------------- 경계

def test_bin_boundaries():
    g = bin_index([0.0, 4.999, 5.0, 29.999, 30.0, 59.999, 60.0, -0.001], n_epoch=2)
    # 0초 → epoch 1의 0번, 29.999초 → epoch 1의 5번, 30초 → epoch 2의 0번, 60초·음수 → 구간 밖
    assert g.tolist() == [0, 0, 1, 5, 6, 11, -1, -1]


def test_boundary_through_acc_channels():
    t, a = _cat(_acc_block(0.0, 25), _acc_block(29.999 - 0.24, 25), _acc_block(30.0, 25))
    *_, obs = acc_channels(t, a, n_epoch=2)
    assert obs.reshape(2, 6).tolist() == [[1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]]


# ---------------------------------------------------------------- hr_obs

def test_hr_obs_rules():
    # 원표본 7.5초, 67.5초 (공백 60초). 칸 중심은 2.5, 7.5, …, 87.5
    z, obs = hr_channels(np.array([7.5, 67.5]), np.array([60.0, 80.0], np.float32), n_epoch=3)
    tc = 2.5 + 5 * np.arange(18)
    got = dict(zip(tc.tolist(), obs.tolist()))
    assert got[2.5] == 0  # 첫 표본 이전: 외삽하지 않는다
    assert got[7.5] == 1  # 원표본과 같은 시각: 그 표본이 양쪽을 겸한다
    assert got[32.5] == 0  # 오른쪽만 30초 초과(35초)
    assert got[37.5] == 1  # 양쪽 정확히 30초
    assert got[42.5] == 0  # 왼쪽만 30초 초과(35초)
    assert got[67.5] == 1  # 마지막 표본과 같은 시각
    assert got[72.5] == 0 and got[87.5] == 0  # 마지막 표본 이후
    assert {c for c, o in got.items() if o == 1} == {7.5, 37.5, 67.5}
    # z-score는 원표본에서: 두 표본이면 −1, +1. 37.5초는 가운데라 0
    zd = dict(zip(tc.tolist(), z.tolist()))
    assert zd[7.5] == pytest.approx(-1) and zd[67.5] == pytest.approx(1) and zd[37.5] == pytest.approx(0)
    assert np.all(z[obs == 0] == 0.0)


def test_hr_obs_counts_exact():
    _, obs = hr_channels(np.array([7.5, 67.5]), np.array([60.0, 80.0], np.float32), n_epoch=3)
    assert np.flatnonzero(obs).tolist() == [1, 7, 13]  # 7.5, 37.5, 67.5초


def test_hr_dense_samples_all_observed():
    t = np.arange(0.0, 90.0, 5.0) + 1.0
    _, obs = hr_channels(t, (60 + np.arange(len(t)) % 3).astype(np.float32), n_epoch=3)
    # 첫 칸 중심 2.5초는 1초 표본 뒤라 관측, 마지막 87.5초는 86초 이후 표본이 없어 결측
    assert obs[:-1].all() and obs[-1] == 0


@pytest.mark.parametrize("t,v", [([10.0], [60.0]), ([], []), ([10.0, 20.0], [60.0, 60.0])])
def test_hr_degenerate_night(t, v):
    z, obs = hr_channels(np.array(t), np.array(v, np.float32), n_epoch=2)
    assert not obs.any() and not z.any()


# ---------------------------------------------------------------- acc_obs, act

def test_acc_obs_24_vs_25():
    t, a = _cat(_acc_block(0.0, 24, (0.3, 0.4, 0.5)), _acc_block(5.0, 25, (0.3, 0.4, 0.5)))
    ax, ay, az, act, dang, obs = acc_channels(t, a, n_epoch=1)
    assert obs.tolist() == [0, 1, 0, 0, 0, 0]
    for ch in (ax, ay, az, act, dang):
        assert ch[0] == 0.0 and np.all(ch[2:] == 0.0)
    assert (ax[1], ay[1], az[1]) == pytest.approx((0.3, 0.4, 0.5))


def test_act_value():
    n = 250
    mag = np.where(np.arange(n) % 2 == 0, 0.99, 1.01)  # 표준편차 0.01
    t = 0.02 * np.arange(n)
    a = np.stack([np.zeros(n), np.zeros(n), mag], 1).astype(np.float32)
    *_, act, _, obs = acc_channels(t, a, n_epoch=1)
    assert obs[0] == 1
    assert act[0] == pytest.approx(np.log(0.01 + ACT_EPS), abs=1e-4)


# ---------------------------------------------------------------- dang

def test_dang_first_and_after_gap():
    # 칸 0~5 중 3번만 결측. 칸마다 각도가 바뀌게 z 성분을 바꾼다
    blocks = []
    for i, z in enumerate([0.0, 0.5, 1.0, None, 0.2, 0.9]):
        if z is not None:
            blocks.append(_acc_block(5.0 * i, 50, (1.0, 0.0, z)))
    t, a = _cat(*blocks)
    *_, dang, obs = acc_channels(t, a, n_epoch=1)
    assert obs.tolist() == [1, 1, 1, 0, 1, 1]
    assert dang[0] == 0.0  # 밤의 첫 칸
    assert dang[3] == 0.0  # 결측 칸
    assert dang[4] == 0.0  # 결측 직후 칸
    assert dang[1] > 0 and dang[2] > 0 and dang[5] > 0  # 그다음 칸부터 값이 있다
    a1 = np.degrees(np.arctan2(0.5, 1.0))
    assert dang[1] == pytest.approx(np.log1p(a1), rel=1e-5)
    assert dang_mask(obs).tolist() == [False, True, True, False, False, True]


def test_dang_across_epoch_boundary():
    # 앞 칸은 epoch을 넘어서도 바로 앞 칸이다(epoch 1의 5번 → epoch 2의 0번)
    t, a = _cat(_acc_block(25.0, 50, (1.0, 0.0, 0.0)), _acc_block(30.0, 50, (1.0, 0.0, 1.0)))
    *_, dang, obs = acc_channels(t, a, n_epoch=2)
    assert obs[5] == 1 and obs[6] == 1
    assert dang[5] == 0.0 and dang[6] == pytest.approx(np.log1p(45.0), rel=1e-5)


# ---------------------------------------------------------------- 밤 하나

def test_night_to_seq_shape_and_missing_zero():
    rng = np.random.default_rng(0)
    n = 4
    hr_t = np.array([3.0, 8.0, 13.0, 50.0])  # 뒤쪽 칸은 심박 결측
    acc_t, acc = _acc_block(0.0, 2000, dt=0.02)  # 0~40초만 가속도
    acc = acc + rng.normal(0, 0.01, acc.shape).astype(np.float32)
    x = night_to_seq(dict(n_epoch=n, hr_t=hr_t, hr_bpm=np.array([60, 62, 64, 61], np.float32),
                          acc_t=acc_t, acc_xyz=acc))
    assert x.shape == (n, 6, 8) and x.dtype == np.float32
    assert np.isfinite(x).all()
    ho, ao = x[..., CH["hr_obs"]], x[..., CH["acc_obs"]]
    assert ho.any() and not ho.all() and ao.any() and not ao.all()
    assert np.all(x[..., CH["hr_z"]][ho == 0] == 0)
    assert np.all(x[..., 2:6][ao == 0] == 0)
    assert np.all(x[..., CH["dang"]][~dang_mask(ao)] == 0)
