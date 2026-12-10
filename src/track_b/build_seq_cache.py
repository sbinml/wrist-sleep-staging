"""공통 캐시 → 트랙 B 시퀀스 캐시 (docs/track_b/plan.md 2절).

    uv run python -m src.track_b.build_seq_cache              → data/track_b/seq_cache/ 생성 + 검사
    uv run python -m src.track_b.build_seq_cache --check-only → 검사만 (results/track_b/checks.md)

밤 하나는 data/track_b/seq_cache/{subject}/{night}.npz 의 x: (n_epoch, 6, 8) float32.
epoch k(1부터)의 i번째 칸(i = 0…5)은 [30(k−1) + 5i, 30(k−1) + 5(i+1)) 초.
결측 위치의 값 채널은 0.0이고 NaN은 없다. ax~dang은 표준화 전 값이다(표준화는 fold마다 data.py가).

공통 캐시(src/common/, data/cache/, data/folds.csv)는 읽기만 한다.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import io
from src.common.epochs import EPOCH_SEC, epoch_index

BIN_SEC = 5.0
N_BIN = int(EPOCH_SEC / BIN_SEC)  # 6
CHANNELS = ["hr_z", "hr_obs", "ax", "ay", "az", "act", "dang", "acc_obs"]
CH = {c: i for i, c in enumerate(CHANNELS)}
INPUT_CHANNELS = {"hr": [0, 1], "acc": [2, 3, 4, 5, 6, 7], "both": list(range(8))}
HR_MAX_GAP = 30.0  # 칸 중심에서 양쪽 원표본까지 허용하는 최대 거리(초)
ACC_MIN_COUNT = 25  # 정상(50 Hz × 5초 = 250개)의 10%
ACT_EPS = 1e-3  # act = log(std + ACT_EPS). 2.2절: 첫 학습 전에 한 번 확정
VERSION = 1
MANUAL_MARK = "<!-- 이 줄 아래는 손으로 쓴 기록. 검사를 다시 돌려도 남는다 -->"


def seq_cache_dir():
    return Path(os.environ.get("WSS_SEQ_CACHE", "data/track_b/seq_cache"))


def bin_index(t_rel, n_epoch):
    """시각 → 밤 전체에서의 칸 번호(0부터, epoch_index·6 + i). 구간 밖이면 -1.

    epoch 경계는 epochs.epoch_index로만 정한다. 칸 번호는 epoch 시작에서의 거리로 정하고,
    부동소수점 때문에 6이 나오는 경우(29.9999…초)는 5로 둔다.
    """
    t = np.asarray(t_rel, dtype=np.float64)
    e = epoch_index(t, n_epoch)
    i = np.clip(np.floor((t - EPOCH_SEC * e) / BIN_SEC), 0, N_BIN - 1).astype(np.int64)
    return np.where(e >= 0, e * N_BIN + i, -1)


def bin_centers(n_epoch):
    """칸 중심 시각(초). 길이 n_epoch·6."""
    e = np.repeat(np.arange(n_epoch), N_BIN)
    i = np.tile(np.arange(N_BIN), n_epoch)
    return EPOCH_SEC * e + BIN_SEC * i + BIN_SEC / 2


def hr_channels(hr_t, hr_bpm, n_epoch):
    """(hr_z, hr_obs), 각 길이 n_epoch·6.

    z-score는 그 밤의 원표본 평균·표준편차(ddof=0)로 먼저 한 뒤 칸 중심으로 선형 보간한다.
    hr_obs = 1: 중심 t_c에 대해 t ≤ t_c인 원표본(왼쪽)과 t ≥ t_c인 원표본(오른쪽)이 모두 있고
    양쪽 거리가 각각 30초 이하. 원표본이 t_c에 정확히 있으면 그 표본이 양쪽을 겸한다.
    """
    m = n_epoch * N_BIN
    tc = bin_centers(n_epoch)
    z = np.zeros(m, np.float32)
    obs = np.zeros(m, np.float32)
    t = np.asarray(hr_t, dtype=np.float64)
    v = np.asarray(hr_bpm, dtype=np.float64)
    if len(t) < 2 or v.std() == 0:
        return z, obs
    vz = (v - v.mean()) / v.std()
    li = np.searchsorted(t, tc, side="right") - 1  # 마지막 t ≤ t_c
    ri = np.searchsorted(t, tc, side="left")  # 첫 t ≥ t_c
    ok = (li >= 0) & (ri < len(t))
    lc, rc = np.clip(li, 0, len(t) - 1), np.clip(ri, 0, len(t) - 1)
    ok &= (tc - t[lc] <= HR_MAX_GAP) & (t[rc] - tc <= HR_MAX_GAP)
    obs[ok] = 1.0
    z[ok] = np.interp(tc[ok], t, vz).astype(np.float32)
    return z, obs


def _bin_sum(g, w, m):
    return np.bincount(g, weights=w, minlength=m)


def acc_channels(acc_t, acc_xyz, n_epoch, act_eps=ACT_EPS):
    """(ax, ay, az, act, dang, acc_obs), 각 길이 n_epoch·6. 결측은 0.0.

    acc_obs = 1: 칸 안 표본이 25개 이상.
    act  = log(칸 안 가속도 크기의 표준편차(ddof=0) + act_eps).
    dang = log1p(|칸 평균 각도 − 앞 칸 평균 각도|). 각도 = atan2(z, √(x²+y²)) (도).
           현재 칸과 앞 칸이 모두 acc_obs = 1일 때만 값이 있다. 밤의 첫 칸은 결측.
    """
    m = n_epoch * N_BIN
    g = bin_index(acc_t, n_epoch)
    keep = g >= 0
    g = g[keep]
    a = np.asarray(acc_xyz, dtype=np.float64)[keep]
    cnt = np.bincount(g, minlength=m)
    obs = cnt >= ACC_MIN_COUNT
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.stack([_bin_sum(g, a[:, j], m) / cnt for j in range(3)], axis=1)
        mag = np.linalg.norm(a, axis=1)
        mm = _bin_sum(g, mag, m) / cnt
        # 두 번 훑는 분산: 평균을 먼저 빼서 제곱합의 소거 오차를 피한다
        dev = mag - mm[g]
        std = np.sqrt(_bin_sum(g, dev * dev, m) / cnt)
        ang = np.degrees(np.arctan2(a[:, 2], np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2)))
        ang_mean = _bin_sum(g, ang, m) / cnt

    out = np.zeros((m, 6), np.float32)
    out[obs, 0:3] = mean[obs]
    out[obs, 3] = np.log(std[obs] + act_eps)
    dang_ok = np.zeros(m, bool)
    dang_ok[1:] = obs[1:] & obs[:-1]
    d = np.zeros(m)
    d[1:] = np.abs(ang_mean[1:] - ang_mean[:-1])
    out[dang_ok, 4] = np.log1p(d[dang_ok])
    out[:, 5] = obs
    return tuple(out[:, j] for j in range(6))


def dang_mask(acc_obs):
    """dang이 정의되는 칸. acc_obs: (..., n_epoch, 6) 또는 평평한 배열. 밤 단위로 넣는다."""
    o = np.asarray(acc_obs).reshape(-1) > 0
    ok = np.zeros_like(o)
    ok[1:] = o[1:] & o[:-1]
    return ok.reshape(np.shape(acc_obs))


def night_to_seq(night, act_eps=ACT_EPS):
    """공통 캐시 dict 하나 → x: (n_epoch, 6, 8) float32."""
    n = night["n_epoch"]
    hz, ho = hr_channels(night["hr_t"], night["hr_bpm"], n)
    acc = acc_channels(night["acc_t"], night["acc_xyz"], n, act_eps)
    x = np.stack([hz, ho, *acc], axis=1).astype(np.float32)
    return x.reshape(n, N_BIN, len(CHANNELS))


def load_seq_night(subject, night, root=None):
    with np.load(Path(root or seq_cache_dir()) / subject / f"{int(night)}.npz") as z:
        return z["x"]


# ---------------------------------------------------------------- 생성

def _build_one(args):
    s, n, out, act_eps = args
    d = io.load_night(s, n)
    x = night_to_seq(d, act_eps)
    (out / s).mkdir(parents=True, exist_ok=True)
    np.savez(out / s / f"{int(n)}.npz", x=x)
    return s, int(n), x.shape[0]


def build(out, jobs=8, act_eps=ACT_EPS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nights = io.list_nights()
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_build_one, [(s, n, out, act_eps) for s, n in nights], chunksize=2))
    pd.DataFrame(rows, columns=["subject", "night", "n_epoch"]).to_csv(out / "index.csv", index=False)
    (out / "meta.json").write_text(json.dumps(dict(
        version=VERSION, channels=CHANNELS, bin_sec=BIN_SEC, n_bin=N_BIN, act_eps=act_eps,
        hr_max_gap=HR_MAX_GAP, acc_min_count=ACC_MIN_COUNT, source_cache=str(io.cache_dir()),
    ), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- 검사 (2.5절)

def _check_one(args):
    """밤 하나의 검사값. 원표본에서 다시 센 값과 시퀀스 캐시를 비교한다."""
    s, n, root, act_eps = args
    from src.common.baseline import epoch_features
    from scipy.stats import spearmanr

    d = io.load_night(s, n)
    x = load_seq_night(s, n, root)
    ne = d["n_epoch"]
    r = dict(subject=s, night=int(n), n_epoch=ne, shape_ok=x.shape == (ne, N_BIN, len(CHANNELS)),
             finite=bool(np.isfinite(x).all()))
    ho, ao = x[..., CH["hr_obs"]], x[..., CH["acc_obs"]]
    dm = dang_mask(ao)
    r["miss_nonzero"] = int((x[..., CH["hr_z"]][ho == 0] != 0).sum()
                            + (x[..., 2:6][ao == 0] != 0).sum()
                            + (x[..., CH["dang"]][~dm] != 0).sum())
    r["obs_binary"] = bool(np.isin(ho, (0, 1)).all() and np.isin(ao, (0, 1)).all())
    # 공통 정의의 관측 비율을 원표본에서 다시 계산
    for k, tk in (("hr", "hr_t"), ("acc", "acc_t")):
        e = epoch_index(d[tk], ne)
        r[f"{k}_cov_re"] = np.unique(e[e >= 0]).size / ne
        r[f"{k}_obs_ep"] = float((x[..., CH[f"{k}_obs"]].max(1) > 0).mean())
        r[f"n_{k}_obs_ep"] = int((x[..., CH[f"{k}_obs"]].max(1) > 0).sum())
        r[f"n_{k}_cov_ep"] = int(np.unique(e[e >= 0]).size)
    # 기준선 특징과의 일치(진단)
    f = epoch_features(d)
    hr_ep = np.where(ho.sum(1) > 0, (x[..., 0] * ho).sum(1) / np.maximum(ho.sum(1), 1), np.nan)
    ok = np.isfinite(hr_ep) & np.isfinite(f.hr_mean.to_numpy())
    r["corr_hr"] = float(np.corrcoef(hr_ep[ok], f.hr_mean.to_numpy()[ok])[0, 1]) if ok.sum() > 2 else np.nan
    act_ep = np.where(ao.sum(1) > 0, (x[..., CH["act"]] * ao).sum(1) / np.maximum(ao.sum(1), 1), np.nan)
    ok = np.isfinite(act_ep) & np.isfinite(f.acc_mag_std.to_numpy())
    r["spearman_act"] = float(spearmanr(act_ep[ok], f.acc_mag_std.to_numpy()[ok])[0]) if ok.sum() > 2 else np.nan
    # act 분포용: 관측 칸의 표준편차(eps 더하기 전)
    std = np.exp(x[..., CH["act"]][ao > 0].astype(np.float64)) - act_eps
    r["_std"] = std
    return r


def check(root, report):
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    idx = io.load_index()
    nights = list(zip(idx.subject, idx.night))
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(_check_one, [(s, n, root, meta["act_eps"]) for s, n in nights], chunksize=2))
    stds = np.concatenate([r.pop("_std") for r in rows])
    t = pd.DataFrame(rows).merge(idx[["subject", "night", "hr_cov", "acc_cov"]], on=["subject", "night"])

    n_nights, n_ep = len(t), int(t.n_epoch.sum())
    crit = {
        "밤 수 253": n_nights == 253,
        "epoch 합 218,277": n_ep == 218277,
        "밤마다 x.shape == (n_epoch, 6, 8)": bool(t.shape_ok.all()),
        "NaN·inf 없음": bool(t.finite.all()),
        "결측 위치의 값 채널이 정확히 0.0": int(t.miss_nonzero.sum()) == 0,
        "obs 채널이 0/1": bool(t.obs_binary.all()),
        "hr_cov 재계산 == index.csv (차이 0)": bool((t.hr_cov_re == t.hr_cov).all()),
        "acc_cov 재계산 == index.csv (차이 0)": bool((t.acc_cov_re == t.acc_cov).all()),
    }
    dh = (t.hr_obs_ep - t.hr_cov).abs()
    da = (t.acc_obs_ep - t.acc_cov).abs()
    wh, wa = t.loc[dh.idxmax()], t.loc[da.idxmax()]
    q = [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
    qs = np.quantile(stds, q)
    lines = [
        "# 트랙 B 시퀀스 캐시 검사 (docs/track_b/plan.md 2.5절)", "",
        f"- 생성: `{root}` (version {meta['version']}, act_eps = {meta['act_eps']:g})",
        f"- 공통 캐시: `{meta['source_cache']}`", f"- 검사 시각: {time.strftime('%Y-%m-%d %H:%M')}", "",
        "## 통과 기준", "", "| 항목 | 결과 |", "|---|---|",
        *[f"| {k} | {'통과' if v else '**실패**'} |" for k, v in crit.items()],
        "", f"밤 {n_nights}개, epoch {n_ep:,}개. 합성 신호 테스트는 `tests/test_track_b_cache.py`.", "",
        "## 진단 (통과 기준 아님)", "",
        "관측 epoch 비율: `hr_obs`·`acc_obs`가 한 칸이라도 1인 epoch 비율과 `hr_cov`·`acc_cov`의 차이.", "",
        "| | 최대 차이 | 평균 차이 | 최대인 밤 (obs 대 cov epoch 수) |", "|---|---|---|---|",
        f"| 심박 | {dh.max() * 100:.2f}%p | {dh.mean() * 100:.3f}%p | {wh.subject}/{wh.night} ({wh.n_hr_obs_ep:,} 대 {wh.n_hr_cov_ep:,}) |",
        f"| 가속도 | {da.max() * 100:.2f}%p | {da.mean() * 100:.3f}%p | {wa.subject}/{wa.night} ({wa.n_acc_obs_ep:,} 대 {wa.n_acc_cov_ep:,}) |",
        "",
        "기준선 특징과의 일치(밤마다 계산, 253박의 분포):", "",
        "| | 최소 | 5% | 중앙값 |", "|---|---|---|---|",
        f"| `hr_z` epoch 평균 vs `hr_mean` (Pearson) | {t.corr_hr.min():.4f} | {t.corr_hr.quantile(.05):.4f} | {t.corr_hr.median():.4f} |",
        f"| `act` epoch 평균 vs `acc_mag_std` (Spearman) | {t.spearman_act.min():.4f} | {t.spearman_act.quantile(.05):.4f} | {t.spearman_act.median():.4f} |",
        "",
        f"## `act`: 관측 칸의 가속도 크기 표준편차 분포 (칸 {len(stds):,}개)", "",
        "| 분위 | " + " | ".join(f"{p:g}" for p in q) + " |",
        "|---|" + "---|" * len(q),
        "| 표준편차(g) | " + " | ".join(f"{v:.2e}" for v in qs) + " |", "",
        "| 표준편차 < | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |", "|---|---|---|---|---|---|",
        "| 칸 비율 | " + " | ".join(f"{(stds < c).mean() * 100:.1f}%" for c in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)) + " |",
        "",
    ]
    report = Path(report)
    report.parent.mkdir(parents=True, exist_ok=True)
    # 표시 줄 아래의 손으로 쓴 기록(결정 사항 등)은 다시 검사해도 남긴다
    old = report.read_text() if report.exists() else ""
    if MANUAL_MARK in old:
        lines += [MANUAL_MARK + old.split(MANUAL_MARK, 1)[1]]
    report.write_text("\n".join(lines))
    t.drop(columns=["shape_ok", "finite", "obs_binary"]).to_csv(report.with_name("seq_cache_nights.csv"), index=False)
    print("\n".join(lines))
    return all(crit.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(seq_cache_dir()))
    ap.add_argument("--report", default="results/track_b/checks.md")
    ap.add_argument("--act-eps", type=float, default=ACT_EPS)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if not a.check_only:
        t0 = time.time()
        build(a.out, a.jobs, a.act_eps)
        print(f"생성 {time.time() - t0:.0f}초 → {a.out}")
    ok = check(a.out, a.report)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
