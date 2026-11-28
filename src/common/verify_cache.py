"""캐시가 기준 캐시(common-v1)와 같은지 확인한다. 받은 캐시든 직접 만든 캐시든 이것으로 검사한다.

    uv run python -m src.common.verify_cache                  # data/cache 를 기준 목록과 비교
    uv run python -m src.common.verify_cache --write          # 기준 목록 다시 쓰기 (공통 담당자만, 동결 전)

npz 파일은 압축 시각이 들어가 바이트가 매번 다르므로, 배열 내용(키·dtype·shape·값)으로 해시를 만든다.
기준 목록: results/checks/cache_manifest.csv (subject, night, n_epoch, sha256)
"""
import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import io

MANIFEST = Path("results/checks/cache_manifest.csv")


def night_hash(sn):
    s, n = sn
    h = hashlib.sha256()
    with np.load(io.cache_dir() / s / f"{int(n)}.npz") as z:
        for k in io.CACHE_KEYS:
            a = np.ascontiguousarray(z[k])
            h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
        n_epoch = len(z["label_expert"])
    return dict(subject=s, night=int(n), n_epoch=n_epoch, sha256=h.hexdigest())


def build_manifest(jobs=4):
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(night_hash, io.list_nights(), chunksize=4))
    return pd.DataFrame(rows).sort_values(["subject", "night"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args()
    cur = build_manifest(a.jobs)
    if a.write:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        cur.to_csv(MANIFEST, index=False)
        print(f"{MANIFEST}: {len(cur)}박")
        return
    ref = pd.read_csv(MANIFEST)
    m = ref.merge(cur, on=["subject", "night"], how="outer", suffixes=("_ref", "_cur"), indicator=True)
    only_ref = m[m._merge == "left_only"]
    only_cur = m[m._merge == "right_only"]
    diff = m[(m._merge == "both") & (m.sha256_ref != m.sha256_cur)]
    ok = only_ref.empty and only_cur.empty and diff.empty
    print(f"기준 {len(ref)}박, 현재 {len(cur)}박, 내용이 다른 밤 {len(diff)}, 빠진 밤 {len(only_ref)}, 남는 밤 {len(only_cur)}")
    for _, r in pd.concat([only_ref, only_cur, diff]).head(10).iterrows():
        print(f"  {r.subject}/{r.night}: {r._merge}")
    # index.csv 도 기준과 비교 (집계 열)
    ref_idx = pd.read_csv("results/checks/index.csv")
    cur_idx = io.load_index()
    cols = ["subject", "night", "n_epoch", "n_auto", "auto_ok", "n_unknown", "n_W", "n_N1", "n_N2", "n_N3", "n_REM",
            "n_hr", "n_acc", "rec_start_fix_sec"]
    same_idx = ref_idx[cols].sort_values(["subject", "night"]).reset_index(drop=True).equals(
        cur_idx[cols].sort_values(["subject", "night"]).reset_index(drop=True))
    print(f"index.csv 집계 열 일치: {same_idx}")
    print("결과:", "같은 캐시" if ok and same_idx else "다른 캐시 — 공통 담당자에게 알릴 것")
    sys.exit(0 if ok and same_idx else 1)


if __name__ == "__main__":
    main()
