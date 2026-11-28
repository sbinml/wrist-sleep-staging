"""원본 → 공통 캐시. data/cache/{subject}/{night}.npz 와 data/cache/index.csv 를 만든다.

    uv run python -m src.common.build_cache --raw data/raw/bidsleep-dataset-1.0.1 --out data/cache -j 6

결정 사항(docs/common-plan.md 0절):
- n_epoch = len(expert_label). 신호는 rec_start 기준 [0, 30·n_epoch) 초 안쪽만 담는다.
- 라벨은 다섯 단계 코드(0~4), Unknown(5) → -1. 자동 라벨은 원래 길이 그대로.
- recStart(동부시간 문자열)는 America/New_York 으로 해석해 Unix 시각으로 바꾼다.
"""
import argparse
import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy.io as sio

from src.common.epochs import EPOCH_SEC, in_range
from src.common.labels import UNKNOWN, from_raw

ET = ZoneInfo("America/New_York")
STAGES = ["W", "N1", "N2", "N3", "REM"]

# 원본 오류로 자동 라벨을 쓰지 않는 밤 (docs/common-plan.md 0절)
#   Bidslab01/4: dreem_label 이 Bidslab00/1 의 것과 바이트 단위로 같음
#   Bidslab30/6: 전문가 라벨과 길이가 다르고 대응이 불분명
AUTO_EXCLUDE = {("Bidslab01", 4), ("Bidslab30", 6)}


def parse_rec_start(s):
    """'2021-12-02 23:11:25' (동부시간) → Unix 초. EST/EDT는 zoneinfo가 처리한다.

    서머타임 종료일의 1시대처럼 두 번 있는 시각은 fold=0(첫 번째, EDT)으로 해석한다.
    """
    local = dt.datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=ET)
    return local.timestamp()


def is_dst_day(rec_start, n_epoch):
    """녹화 구간(앞뒤 하루 포함) 안에서 UTC 오프셋이 바뀌면 True."""
    t = [rec_start - 86400, rec_start, rec_start + EPOCH_SEC * n_epoch, rec_start + EPOCH_SEC * n_epoch + 86400]
    offs = {dt.datetime.fromtimestamp(x, ET).utcoffset() for x in t}
    return len(offs) > 1


def read_labels(path):
    m = sio.loadmat(path)
    rec = m["recStart"]
    rec = rec.item() if rec.dtype.kind == "U" else str(np.asarray(rec).ravel()[0])
    return rec, m["expert_label"].ravel(), m["dreem_label"].ravel()


def read_hr(path):
    df = pd.read_csv(path, header=None, names=["t", "bpm"], engine="pyarrow")
    return df["t"].to_numpy(np.float64), df["bpm"].to_numpy(np.float32)


def read_motion(path):
    df = pd.read_csv(path, engine="pyarrow")
    cols = [c.strip() for c in df.columns]
    if cols[:4] != ["Timestamp", "x", "y", "z"]:
        raise ValueError(f"{path}: 예상과 다른 열 {cols}")
    a = df.to_numpy()
    return a[:, 0].astype(np.float64), a[:, 1:4].astype(np.float32)


def build_night(raw_night: Path, out_dir: Path):
    subject, night = raw_night.parent.name, int(raw_night.name)
    rec_local, expert_raw, auto_raw = read_labels(raw_night / "labels.mat")
    rec_start = parse_rec_start(rec_local)
    expert, auto = from_raw(expert_raw), from_raw(auto_raw)
    n_epoch = len(expert)

    hr_t, hr_bpm = read_hr(raw_night / "hr.csv")
    acc_t, acc_xyz = read_motion(raw_night / "motion.csv")
    hr_t, acc_t = hr_t - rec_start, acc_t - rec_start
    hk, ak = in_range(hr_t, n_epoch), in_range(acc_t, n_epoch)
    # 시각 순 정렬 보장(원본이 이미 정렬돼 있으면 그대로)
    ho, ao = np.argsort(hr_t[hk], kind="stable"), np.argsort(acc_t[ak], kind="stable")

    (out_dir / subject).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / subject / f"{night}.npz",
        rec_start=np.float64(rec_start),
        hr_t=hr_t[hk][ho], hr_bpm=hr_bpm[hk][ho],
        acc_t=acc_t[ak][ao], acc_xyz=acc_xyz[ak][ao],
        label_expert=expert, label_auto=auto,
    )
    return dict(
        subject=subject, night=night, rec_start=rec_start, rec_start_local=rec_local,
        n_epoch=n_epoch, n_auto=len(auto),
        auto_ok=int((subject, night) not in AUTO_EXCLUDE and len(auto) == n_epoch),
        n_unknown=int((expert == UNKNOWN).sum()),
        **{f"n_{c}": int((expert == i).sum()) for i, c in enumerate(STAGES)},
        n_hr=int(hk.sum()), n_acc=int(ak.sum()),
        n_hr_dropped=int((~hk).sum()), n_acc_dropped=int((~ak).sum()),
        hr_first=float(hr_t.min()) if len(hr_t) else np.nan,
        acc_first=float(acc_t.min()) if len(acc_t) else np.nan,
        dst_day=int(is_dst_day(rec_start, n_epoch)),
    )


def find_nights(raw: Path):
    return sorted(
        (p for p in raw.glob("Bidslab*/*") if p.is_dir() and p.name.isdigit()),
        key=lambda p: (p.parent.name, int(p.name)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/bidsleep-dataset-1.0.1")
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    nights = find_nights(raw)
    if not nights:
        raise SystemExit(f"{raw} 아래에 BidslabXX/N 폴더가 없다")
    print(f"{len(nights)}박 처리 시작")
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(build_night, nights, [out] * len(nights)))
    idx = pd.DataFrame(rows).sort_values(["subject", "night"])
    idx.to_csv(out / "index.csv", index=False)
    print(f"{idx.subject.nunique()}명, {len(idx)}박, n_epoch 합 {idx.n_epoch.sum()}, "
          f"Unknown {idx.n_unknown.sum()}, 평가 대상 {idx.n_epoch.sum() - idx.n_unknown.sum()}")


if __name__ == "__main__":
    main()
