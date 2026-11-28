"""동결 전 검사(docs/common-plan.md 7단계). 결과는 results/checks/ 에 남고, 팀원은 이 결과로 검수한다.

    uv run python -m src.common.checks                 # 전체
    uv run python -m src.common.checks --skip-shift    # 라벨 이동 진단(수 분 걸림) 생략

판정: PASS / FAIL(동결 불가) / WARN(문서 수정이나 확인이 필요하지만 동결은 가능) / INFO
"""
import argparse
import datetime as dt
import hashlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import io  # noqa: E402
from src.common.build_cache import AUTO_EXCLUDE, ET, REC_START_FIX_SEC, parse_rec_start  # noqa: E402
from src.common.epochs import EPOCH_SEC, to_epoch  # noqa: E402

# 기준 수치 (docs/plan.md 3.2절, docs/common-plan.md 0절)
EXPECT = dict(subjects=47, nights=253, n_epoch=218_277, n_unknown=2_363, n_eval=215_914, n_auto=218_439)
EXPECT_LEN_MISMATCH = {("Bidslab01", 4), ("Bidslab30", 6)}
EXPECT_AUTO_DUP = {frozenset({("Bidslab00", 1), ("Bidslab01", 4)})}
# subject.md 3절의 4단계 비율(%, Unknown 제외)
DOC_DIST = dict(Wake=11.0, Light=44.6, Deep=18.5, REM=25.9)
OFFSET_LIMIT_SEC = 1800  # 첫 표본 − recStart 가 이보다 크게 벗어나면 확인 대상
HOUR_TOL_SEC = 300  # 시작·끝이 함께 ±1시간(±5분) 밀린 밤을 시차 의심으로 본다


class Report:
    def __init__(self):
        self.rows = []
        self.sections = []

    def add(self, name, status, detail):
        self.rows.append((name, status, detail))
        print(f"[{status}] {name}: {detail}")

    def section(self, title, body):
        self.sections.append(f"## {title}\n\n{body}\n")

    def write(self, path):
        lines = ["# 동결 전 검사 결과", "", f"실행: {dt.datetime.now():%Y-%m-%d %H:%M:%S} · 캐시: `{io.cache_dir()}`", "",
                 "| 검사 | 판정 | 내용 |", "|---|---|---|"]
        lines += [f"| {n} | {s} | {d} |" for n, s, d in self.rows]
        path.write_text("\n".join(lines) + "\n\n" + "\n".join(self.sections))

    @property
    def failed(self):
        return any(s == "FAIL" for _, s, _ in self.rows)


def _eq(rep, name, got, want):
    rep.add(name, "PASS" if got == want else "FAIL", f"{got:,} (기준 {want:,})")


# ---------------------------------------------------------------- 1. 규모와 분포

def check_scale(rep, idx):
    _eq(rep, "피험자 수", idx.subject.nunique(), EXPECT["subjects"])
    _eq(rep, "밤 수", len(idx), EXPECT["nights"])
    _eq(rep, "n_epoch 합 (전문가 라벨 길이)", int(idx.n_epoch.sum()), EXPECT["n_epoch"])
    _eq(rep, "Unknown epoch", int(idx.n_unknown.sum()), EXPECT["n_unknown"])
    _eq(rep, "평가 대상 epoch", int(idx.n_epoch.sum() - idx.n_unknown.sum()), EXPECT["n_eval"])
    _eq(rep, "자동 라벨 길이 합", int(idx.n_auto.sum()), EXPECT["n_auto"])
    stage_sum = idx[["n_W", "n_N1", "n_N2", "n_N3", "n_REM", "n_unknown"]].sum(axis=1)
    bad = int((stage_sum != idx.n_epoch).sum())
    rep.add("단계별 개수 합 = n_epoch", "PASS" if bad == 0 else "FAIL", f"어긋난 밤 {bad}개")

    c = idx[["n_W", "n_N1", "n_N2", "n_N3", "n_REM"]].sum()
    four = pd.Series({"Wake": c.n_W, "Light": c.n_N1 + c.n_N2, "Deep": c.n_N3, "REM": c.n_REM})
    pct = (four / four.sum() * 100).round(2)
    diff = {k: round(float(pct[k]) - v, 2) for k, v in DOC_DIST.items()}
    ok = all(abs(d) < 0.1 for d in diff.values())
    rep.add("4단계 분포 대 subject.md", "PASS" if ok else "WARN",
            " / ".join(f"{k} {pct[k]:.1f}%" for k in pct.index) + ("" if ok else f" (문서와 차이 {diff}, 문서를 집계값으로 고칠 것)"))
    five = (c / c.sum() * 100).round(2)
    rep.section("클래스 분포 (전문가 라벨, Unknown 제외)",
                "| 단계 | epoch | % |\n|---|---:|---:|\n"
                + "\n".join(f"| {k[2:]} | {int(c[k]):,} | {five[k]:.2f} |" for k in c.index)
                + f"\n\n4단계: " + ", ".join(f"{k} {pct[k]:.2f}%" for k in pct.index)
                + f"\n\nUnknown: {int(idx.n_unknown.sum()):,} ({idx.n_unknown.sum() / idx.n_epoch.sum() * 100:.2f}%)")


# ---------------------------------------------------------------- 2. 라벨 길이와 자동 라벨

def _auto_hash(sn):
    s, n = sn
    with np.load(io.cache_dir() / s / f"{int(n)}.npz") as z:
        a = z["label_auto"]
    return s, int(n), hashlib.sha256(a.tobytes()).hexdigest(), len(a)


def check_auto_labels(rep, idx, jobs):
    mism = {(s, int(n)) for s, n, e, a in zip(idx.subject, idx.night, idx.n_epoch, idx.n_auto) if e != a}
    rep.add("두 라벨 길이가 다른 밤", "PASS" if mism == EXPECT_LEN_MISMATCH else "FAIL",
            ", ".join(f"{s}/{n}" for s, n in sorted(mism)) or "없음")

    with ProcessPoolExecutor(jobs) as ex:
        hs = pd.DataFrame(list(ex.map(_auto_hash, io.list_nights())), columns=["subject", "night", "sha", "len"])
    dups = set()
    for _, g in hs.groupby("sha"):
        if len(g) > 1:
            dups.add(frozenset(zip(g.subject, g.night)))
    rep.add("자동 라벨이 똑같은 밤", "PASS" if dups == EXPECT_AUTO_DUP else "FAIL",
            "; ".join(" = ".join(f"{s}/{n}" for s, n in sorted(d)) for d in dups) or "없음")

    flagged = {(s, int(n)) for s, n, ok in zip(idx.subject, idx.night, idx.auto_ok) if not ok}
    rep.add("auto_ok=0 인 밤", "PASS" if flagged == AUTO_EXCLUDE else "FAIL",
            ", ".join(f"{s}/{n}" for s, n in sorted(flagged)))


# ---------------------------------------------------------------- 3. epoch 경계와 신호 범위

def _signal_range(sn):
    s, n = sn
    d = io.load_night(s, n)
    end = EPOCH_SEC * d["n_epoch"]
    out = dict(subject=s, night=int(n))
    for k in ("hr_t", "acc_t"):
        t = d[k]
        out[f"{k}_min"] = float(t.min()) if len(t) else np.nan
        out[f"{k}_max"] = float(t.max()) if len(t) else np.nan
        out[f"{k}_bad"] = int(((t < 0) | (t >= end)).sum())
        out[f"{k}_unsorted"] = int((np.diff(t) < 0).sum())
    return out


def check_epochs(rep, jobs):
    unit = [to_epoch(0.0) == 1, to_epoch(29.999) == 1, to_epoch(30.0) == 2]
    rep.add("epoch 경계 (0초→1, 29.999초→1, 30초→2)", "PASS" if all(unit) else "FAIL", str([bool(u) for u in unit]))
    with ProcessPoolExecutor(jobs) as ex:
        r = pd.DataFrame(list(ex.map(_signal_range, io.list_nights())))
    bad = int(r.hr_t_bad.sum() + r.acc_t_bad.sum())
    rep.add("캐시 신호가 [0, 30·n_epoch) 안쪽", "PASS" if bad == 0 else "FAIL", f"구간 밖 표본 {bad}개")
    uns = int(r.hr_t_unsorted.sum() + r.acc_t_unsorted.sum())
    rep.add("캐시 신호 시각 정렬", "PASS" if uns == 0 else "FAIL", f"역순 {uns}곳")
    empty = int(r.hr_t_min.isna().sum())
    rep.add("심박이 하나도 없는 밤", "INFO", f"{empty}박")


# ---------------------------------------------------------------- 4. 시간대

def check_timezone(rep, idx, out):
    fix = np.array([REC_START_FIX_SEC.get((s, int(n)), 0.0) for s, n in zip(idx.subject, idx.night)])
    conv = np.array([parse_rec_start(s) for s in idx.rec_start_local]) + fix
    bad = int((np.abs(conv - idx.rec_start.to_numpy()) > 1e-6).sum())
    rep.add("rec_start = ET 문자열의 UTC 변환 (+보정 목록)", "PASS" if bad == 0 else "FAIL", f"어긋난 밤 {bad}개")
    ok_fix = np.allclose(idx.rec_start_fix_sec.to_numpy(), fix)
    fixed = idx[idx.rec_start_fix_sec != 0]
    rep.add("rec_start 보정이 적용된 밤", "PASS" if ok_fix else "FAIL",
            ", ".join(f"{s}/{n} {v:+.0f}초" for s, n, v in zip(fixed.subject, fixed.night, fixed.rec_start_fix_sec)) or "없음")

    def hour_shifted(start, end):
        near = lambda x, h: (x - h).abs() <= HOUR_TOL_SEC
        return (near(start, 3600) & near(end, 3600)) | (near(start, -3600) & near(end, -3600))

    raw_sus = idx[hour_shifted(idx.watch_start_off_raw, idx.watch_end_off_raw)]
    raw_set = {(s, int(n)) for s, n in zip(raw_sus.subject, raw_sus.night)}
    rep.add("원본에서 시작·끝이 함께 약 1시간 밀린 밤 = 보정 목록", "PASS" if raw_set == set(REC_START_FIX_SEC) else "FAIL",
            ", ".join(f"{s}/{n}" for s, n in sorted(raw_set)) or "없음")
    post = idx[hour_shifted(idx.watch_start_off, idx.watch_end_off)]
    rep.add("보정 후 시작·끝이 함께 약 1시간 밀린 밤", "PASS" if post.empty else "FAIL", f"{len(post)}박")
    rep.section("rec_start 보정",
                "```\n" + fixed[["subject", "night", "rec_start_local", "rec_start_fix_sec", "watch_start_off_raw",
                                  "watch_end_off_raw", "watch_start_off", "watch_end_off", "hr_cov", "acc_cov"]].round(1).to_string(index=False) + "\n```")

    loc = pd.to_datetime(idx.rec_start_local)
    rep.add("녹화 기간", "INFO", f"{loc.min():%Y-%m-%d} ~ {loc.max():%Y-%m-%d}")

    off = idx.watch_start_off
    far = idx[off.abs() > OFFSET_LIMIT_SEC]
    rep.add(f"첫 표본 − recStart 가 ±{OFFSET_LIMIT_SEC}초 안쪽", "PASS" if far.empty else "WARN",
            f"중앙값 {off.median():.0f}초, 범위 {off.min():.0f}~{off.max():.0f}초"
            + ("" if far.empty else f"; 벗어난 밤 {', '.join(f'{s}/{n}' for s, n in zip(far.subject, far.night))}"))
    end = idx.watch_end_off
    rep.add("워치 기록 끝 − 라벨 끝", "INFO",
            f"중앙값 {end.median():.0f}초, ±30분 안쪽 {int((end.abs() <= 1800).sum())}박, "
            f"라벨 끝보다 하루 이상 더 기록된 밤 {int((end > 86400).sum())}박(여러 밤을 담은 워치 파일)")

    dst = idx[idx.dst_day == 1].copy()
    if dst.empty:
        rep.add("서머타임 전환 전후 밤", "FAIL", "검사 대상 0박")
        return
    dst["offset_sec"] = off[dst.index]
    dst["utc"] = [dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") for t in dst.rec_start]
    dst["utc_offset_h"] = [dt.datetime.fromtimestamp(t, ET).utcoffset().total_seconds() / 3600 for t in dst.rec_start]
    normal = off[idx.dst_day == 0]
    lo, hi = normal.median() - 900, normal.median() + 900  # 1시간 오류(±3600초)를 확실히 가르는 폭
    odd = dst[(dst.offset_sec < lo) | (dst.offset_sec > hi)]
    rep.add("서머타임 전환 전후 밤", "PASS" if odd.empty else "FAIL",
            f"{len(dst)}박 검사; 첫 표본 오프셋이 다른 밤 분포({lo:.0f}~{hi:.0f}초)를 벗어난 밤 {len(odd)}개")
    cols = ["subject", "night", "rec_start_local", "utc", "utc_offset_h", "offset_sec"]
    dst[cols].to_csv(out / "dst_nights.csv", index=False)
    rep.section("서머타임 전환 전후 밤", "```\n" + dst[cols].to_string(index=False) + "\n```")


# ---------------------------------------------------------------- 5. fold와 평가기

def check_folds(rep, idx):
    folds = io.load_folds()
    ok = set(folds.subject) == set(idx.subject) and folds.subject.is_unique
    rep.add("folds.csv 피험자 = 캐시 피험자", "PASS" if ok else "FAIL", f"{len(folds)}명")
    eps = (idx.n_epoch - idx.n_unknown).groupby(idx.subject).sum()
    s = folds.assign(e=folds.subject.map(eps)).groupby("fold").agg(n=("subject", "size"), e=("e", "sum"))
    rep.add("fold 구성", "INFO", ", ".join(f"fold{f}: {r.n}명 {r.e:,}epoch" for f, r in s.iterrows()))


def check_evaluator_tests(rep):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["(출력 없음)"])[-1]
    rep.add("테스트 (평가기·경계·캐시 생성)", "PASS" if r.returncode == 0 else "FAIL", last)


def check_baseline_file(rep):
    p = Path("preds/baseline/logreg__both__4.parquet")
    if not p.exists():
        rep.add("기준선 예측 파일 평가", "FAIL", f"{p} 없음 (baseline 먼저 실행)")
        return
    from src.common.evaluate import PredFileError, evaluate
    try:
        m = evaluate(p)
    except PredFileError as e:
        rep.add("기준선 예측 파일 평가", "FAIL", str(e))
        return
    rep.add("기준선 예측 파일 평가", "PASS" if not m["warnings"] else "WARN",
            f"macro-F1 {m['macro_f1']:.4f}, κ {m['kappa']:.4f}, acc {m['accuracy']:.4f}, {m['n_rows']:,}행")


# ---------------------------------------------------------------- 6. 라벨 이동 진단

def check_shift(rep, out, jobs, shifts=range(-5, 6)):
    from sklearn.metrics import f1_score

    from src.common.baseline import build_feature_table, run_cv
    from src.common.preds import prob_cols

    table = build_feature_table(jobs)
    rows = []
    for s in shifts:
        p, _ = run_cv(table, "both", 4, label_shift=s)
        p = p[p.y_true >= 0]
        f1 = f1_score(p.y_true, p[prob_cols(4)].to_numpy().argmax(1), average="macro")
        rows.append((s, f1))
        print(f"  shift {s:+d}: macro-F1 {f1:.4f}")
    df = pd.DataFrame(rows, columns=["shift", "macro_f1"])
    df.to_csv(out / "label_shift.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(df["shift"], df.macro_f1, "o-")
    ax.axvline(0, color="gray", lw=1, ls="--")
    ax.set_xlabel("label shift (epochs)")
    ax.set_ylabel("macro-F1 (logreg, both, 4-class)")
    fig.tight_layout()
    fig.savefig(out / "label_shift.png", dpi=150)
    plt.close(fig)
    best = int(df.loc[df.macro_f1.idxmax(), "shift"])
    rep.add("라벨 이동 진단 (동결 조건 아님)", "INFO" if abs(best) <= 1 else "WARN",
            f"최고점 shift {best:+d}; " + ", ".join(f"{s:+d}:{f:.3f}" for s, f in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/checks")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--skip-shift", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = io.load_index()
    rep = Report()
    check_scale(rep, idx)
    check_auto_labels(rep, idx, a.jobs)
    check_epochs(rep, a.jobs)
    check_timezone(rep, idx, out)
    check_folds(rep, idx)
    check_evaluator_tests(rep)
    check_baseline_file(rep)
    if not a.skip_shift:
        check_shift(rep, out, a.jobs)
    rep.write(out / "report.md")
    print(f"\n{out / 'report.md'} — {'FAIL 있음: 동결 불가' if rep.failed else 'FAIL 없음'}")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
