"""실제 캐시와 같은 형식의 가짜 캐시를 만든다. 트랙 코드 골격을 미리 짜는 용도.

    uv run python -m src.common.make_fake_cache --out data/fake_cache
    WSS_CACHE=data/fake_cache WSS_FOLDS=data/fake_cache/folds.csv uv run python ...

실제 캐시와 같은 점: 파일 구조, 키, dtype, 라벨 코드, index.csv 열, folds.csv 열.
일부러 넣은 경우: Unknown epoch, 심박이 빈 구간, 자동 라벨 길이가 다른 밤(auto_ok=0).
값은 난수라 성능은 의미 없다. 가속도는 실제 원본처럼 약 50 Hz다.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.build_cache import is_dst_day
from src.common.labels import UNKNOWN

ACC_HZ = 50.0  # 실제 원본 motion.csv 간격 약 0.02초
STAGE_HR = np.array([70.0, 62.0, 58.0, 55.0, 64.0])  # W, N1, N2, N3, REM 평균 심박
STAGE_MOVE = np.array([0.08, 0.02, 0.01, 0.005, 0.01])  # 단계별 움직임 크기(g)


def fake_labels(rng, n):
    """단계가 몇 분씩 이어지는 라벨(0~4)."""
    out = np.empty(n, dtype=np.int8)
    i, stage = 0, 0
    while i < n:
        run = int(rng.integers(4, 40))
        out[i:i + run] = stage
        i += run
        stage = int(rng.choice(5, p=[0.12, 0.08, 0.42, 0.16, 0.22]))
    out[:5] = 0
    return out


def fake_night(rng, n_epoch, gap=False):
    lab = fake_labels(rng, n_epoch)
    dur = 30.0 * n_epoch
    # 심박: 약 5초 간격, 불규칙
    hr_t = np.cumsum(rng.uniform(3.0, 7.0, size=int(dur / 5) + 50))
    hr_t = hr_t[hr_t < dur]
    if gap:  # 20분 동안 심박 없음
        g0 = dur * 0.4
        hr_t = hr_t[(hr_t < g0) | (hr_t > g0 + 1200)]
    st = lab[(hr_t // 30).astype(int)]
    hr_bpm = (STAGE_HR[st] + rng.normal(0, 3, len(hr_t))).astype(np.float32)
    # 가속도
    acc_t = np.arange(0, dur, 1 / ACC_HZ) + rng.normal(0, 0.002, int(np.ceil(dur * ACC_HZ)))
    acc_t = np.sort(acc_t[(acc_t >= 0) & (acc_t < dur)])
    st = lab[(acc_t // 30).astype(int)]
    acc = np.tile([0.0, 0.0, -1.0], (len(acc_t), 1)) + rng.normal(0, 1, (len(acc_t), 3)) * STAGE_MOVE[st][:, None]
    expert = lab.copy()
    expert[-3:] = UNKNOWN
    auto = expert.copy()
    flip = rng.random(n_epoch) < 0.2
    auto[flip] = rng.integers(0, 5, flip.sum())
    return dict(hr_t=hr_t, hr_bpm=hr_bpm, acc_t=acc_t, acc_xyz=acc.astype(np.float32),
                label_expert=expert, label_auto=auto.astype(np.int8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake_cache")
    ap.add_argument("--subjects", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    rows = []
    t0 = 1645000000.0  # 2022-02 중순. 날짜가 2022-03-13 서머타임 전환을 걸치게 한다
    for s in range(a.subjects):
        subj = f"Fake{s:02d}"
        (out / subj).mkdir(parents=True, exist_ok=True)
        for night in range(1, int(rng.integers(3, 5)) + 1):
            n_epoch = int(rng.integers(700, 960))
            d = fake_night(rng, n_epoch, gap=(s == 0 and night == 1))
            auto_ok = 1
            if s == 1 and night == 2:  # 자동 라벨 길이가 다른 밤
                d["label_auto"] = np.concatenate([d["label_auto"], np.zeros(40, np.int8)])
                auto_ok = 0
            rec_start = t0 + 86400 * (4 * s + night)
            np.savez_compressed(out / subj / f"{night}.npz", rec_start=np.float64(rec_start), **d)
            e = d["label_expert"]
            rows.append(dict(
                subject=subj, night=night, rec_start=rec_start, rec_start_fix_sec=0.0,
                rec_start_local=pd.Timestamp(rec_start, unit="s", tz="UTC").tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M:%S"),
                n_epoch=n_epoch, n_auto=len(d["label_auto"]), auto_ok=auto_ok,
                n_unknown=int((e == UNKNOWN).sum()),
                **{f"n_{c}": int((e == i).sum()) for i, c in enumerate(["W", "N1", "N2", "N3", "REM"])},
                n_hr=len(d["hr_t"]), n_acc=len(d["acc_t"]), n_hr_dropped=0, n_acc_dropped=0,
                hr_first=float(d["hr_t"].min()), acc_first=float(d["acc_t"].min()),
                hr_last=float(d["hr_t"].max()), acc_last=float(d["acc_t"].max()),
                hr_cov=1.0, acc_cov=1.0, n_hr_malformed=0, n_acc_malformed=0,
                watch_start_off=float(min(d["hr_t"].min(), d["acc_t"].min())),
                watch_end_off=float(max(d["hr_t"].max(), d["acc_t"].max()) - 30 * n_epoch),
                watch_start_off_raw=float(min(d["hr_t"].min(), d["acc_t"].min())),
                watch_end_off_raw=float(max(d["hr_t"].max(), d["acc_t"].max()) - 30 * n_epoch),
                dst_day=int(is_dst_day(rec_start, n_epoch)),
            ))
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    subj = sorted({r["subject"] for r in rows})
    pd.DataFrame({"subject": subj, "fold": [i % 5 for i in range(len(subj))]}).to_csv(out / "folds.csv", index=False)
    print(f"{out}: {len(subj)}명, {len(rows)}박, {sum(r['n_epoch'] for r in rows)} epoch")


if __name__ == "__main__":
    main()
