"""원본 → 공통 캐시. data/cache/{subject}/{night}.npz 와 data/cache/index.csv 를 만든다.

    uv run python -m src.common.build_cache --raw data/raw/bidsleep-dataset-1.0.1 --out data/cache -j 6

결정 사항(docs/common-plan.md 0절):
- n_epoch = len(expert_label). 신호는 rec_start 기준 [0, 30·n_epoch) 초 안쪽만 담는다.
- 라벨은 다섯 단계 코드(0~4), Unknown(5) → -1. 자동 라벨은 원래 길이 그대로.
- recStart(동부시간 문자열)는 America/New_York 으로 해석해 Unix 시각으로 바꾼다.
- REC_START_FIX_SEC 에 있는 밤은 신호를 자르기 전에 rec_start 를 보정한다(워치와 라벨의 시차 보정).
"""
import argparse
import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy.io as sio

from src.common.epochs import EPOCH_SEC, epoch_index, in_range
from src.common.labels import UNKNOWN, from_raw

ET = ZoneInfo("America/New_York")
STAGES = ["W", "N1", "N2", "N3", "REM"]

# 원본 오류로 자동 라벨을 쓰지 않는 밤 (docs/common-plan.md 0절)
#   Bidslab01/4: dreem_label 이 Bidslab00/1 의 것과 바이트 단위로 같음
#   Bidslab30/6: 전문가 라벨과 길이가 다르고 대응이 불분명
AUTO_EXCLUDE = {("Bidslab01", 4), ("Bidslab30", 6)}

# 워치 신호와 라벨 사이에 시차가 관찰되어 rec_start 에 더하는 초 (docs/common-plan.md 0절)
#   Bidslab68/2 (+3600): 워치 첫 표본이 라벨 시작보다 +59분, 마지막 표본이 라벨 끝보다 +58분으로
#     시작과 끝이 함께 밀려 있다(253박 중 유일). +3600초 보정 시 단독 각성 epoch 17과
#     각성 구간 102~106에 움직임·심박 상승이 30초 단위로 맞고, 이 밤을 학습에서 뺀 기준선의
#     κ가 0.06 → 0.15로 오른다. 같은 피험자의 다른 밤은 같은 보정에서 κ가 떨어진다.
#     어느 장비의 시각이 틀렸는지는 확정할 수 없다(사람이 변환한 recStart 문자열 쪽일 가능성).
#   보정은 신호를 [0, 30·n_epoch) 로 자르기 전에 적용해야 한다(뒤 58분이 잘려 나가지 않도록).
REC_START_FIX_SEC = {("Bidslab68", 2): 3600.0}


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


def read_csv_robust(path, names, header, drop_unterminated):
    """잘린 파일을 견디는 CSV 읽기. (값 배열, 버린 행 수)를 돌려준다.

    공개 원본의 사정(SHA256은 일치하므로 배포본 자체가 이렇다):
    - hr.csv 는 253개 모두 마지막 줄 끝에 줄바꿈이 없고, 그 줄은 보통 온전하다 → drop_unterminated=False.
      Bidslab42/3 hr.csv 의 마지막 줄은 시각만 있어 열 수 검사에서 버려진다.
    - motion.csv 는 원래 줄바꿈으로 끝난다. 줄바꿈이 없는 4개(Bidslab16/2, 42/1, 42/3, 42/4)는 마지막 줄이
      잘렸고, 16/2·42/1 은 열 4개가 다 있지만 z 값이 잘려 있다 → drop_unterminated=True 로 마지막 줄을 버린다.
    그 밖에 열 수가 맞지 않거나 값이 비거나 숫자가 아닌 행도 버린다.
    """
    import io as _io

    import pyarrow.csv as pacsv

    raw = Path(path).read_bytes()
    dropped = 0
    if drop_unterminated and raw and not raw.endswith(b"\n"):
        raw = raw[: raw.rfind(b"\n") + 1]
        dropped += 1
    skipped = []

    def on_bad(row):
        skipped.append(row.text)
        return "skip"

    tbl = pacsv.read_csv(
        _io.BytesIO(raw),
        read_options=pacsv.ReadOptions(column_names=None if header else names, autogenerate_column_names=False),
        parse_options=pacsv.ParseOptions(invalid_row_handler=on_bad),
        convert_options=pacsv.ConvertOptions(column_types={n: "float64" for n in names}),
    )
    cols = [c.strip() for c in tbl.column_names]
    if cols != names:
        raise ValueError(f"{path}: 예상과 다른 열 {cols}")
    a = np.column_stack([tbl.column(i).to_numpy(zero_copy_only=False) for i in range(len(names))]).astype(np.float64)
    ok = np.isfinite(a).all(1)
    dropped += len(skipped) + int((~ok).sum())
    return a[ok], dropped


def read_hr(path):
    a, dropped = read_csv_robust(path, ["t", "bpm"], header=False, drop_unterminated=False)
    return a[:, 0], a[:, 1].astype(np.float32), dropped


def read_motion(path):
    a, dropped = read_csv_robust(path, ["Timestamp", "x", "y", "z"], header=True, drop_unterminated=True)
    return a[:, 0], a[:, 1:4].astype(np.float32), dropped


def build_night(raw_night: Path, out_dir: Path):
    subject, night = raw_night.parent.name, int(raw_night.name)
    rec_local, expert_raw, auto_raw = read_labels(raw_night / "labels.mat")
    fix = REC_START_FIX_SEC.get((subject, night), 0.0)
    rec_start = parse_rec_start(rec_local) + fix
    expert, auto = from_raw(expert_raw), from_raw(auto_raw)
    n_epoch = len(expert)

    hr_t, hr_bpm, hr_bad = read_hr(raw_night / "hr.csv")
    acc_t, acc_xyz, acc_bad = read_motion(raw_night / "motion.csv")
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
        subject=subject, night=night, rec_start=rec_start, rec_start_local=rec_local, rec_start_fix_sec=fix,
        n_epoch=n_epoch, n_auto=len(auto),
        auto_ok=int((subject, night) not in AUTO_EXCLUDE and len(auto) == n_epoch),
        n_unknown=int((expert == UNKNOWN).sum()),
        **{f"n_{c}": int((expert == i).sum()) for i, c in enumerate(STAGES)},
        n_hr=int(hk.sum()), n_acc=int(ak.sum()),
        n_hr_dropped=int((~hk).sum()), n_acc_dropped=int((~ak).sum()),
        n_hr_malformed=hr_bad, n_acc_malformed=acc_bad,
        hr_cov=_coverage(hr_t[hk], n_epoch), acc_cov=_coverage(acc_t[ak], n_epoch),
        hr_last=float(hr_t.max()) if len(hr_t) else np.nan,
        acc_last=float(acc_t.max()) if len(acc_t) else np.nan,
        hr_first=float(hr_t.min()) if len(hr_t) else np.nan,
        acc_first=float(acc_t.min()) if len(acc_t) else np.nan,
        # 워치 기록의 시작·끝 − 라벨의 시작·끝 (보정 후, 그리고 보정 전 원본 기준)
        watch_start_off=_nanmin(hr_t, acc_t), watch_end_off=_nanmax(hr_t, acc_t) - EPOCH_SEC * n_epoch,
        watch_start_off_raw=_nanmin(hr_t, acc_t) + fix, watch_end_off_raw=_nanmax(hr_t, acc_t) - EPOCH_SEC * n_epoch + fix,
        dst_day=int(is_dst_day(rec_start, n_epoch)),
    )


def _nanmin(*arrs):
    v = [a.min() for a in arrs if len(a)]
    return float(min(v)) if v else np.nan


def _nanmax(*arrs):
    v = [a.max() for a in arrs if len(a)]
    return float(max(v)) if v else np.nan


def _coverage(t_rel, n_epoch):
    """표본이 하나 이상 있는 epoch의 비율."""
    idx = epoch_index(t_rel, n_epoch)
    return float(np.unique(idx[idx >= 0]).size / n_epoch) if n_epoch else np.nan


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
