"""통합 결과표: 계열 간 비교, 앙상블, 연결 실험, 시간 오차 (docs/common/plan.md 4.4절).

    uv run python -m src.integration.report        → results/integration/report.md

지표는 평가 스크립트가 낸 results/{track}/{이름}/metrics.json과 per_subject.csv에서만 읽는다(보고서 숫자 규칙).
예외는 문맥 없는 특징 기반 모델 두 행이다. 예측 파일이 저장소에 없어서 트랙 A가 넘긴
results/track_a/comparisons.csv에서 읽고, 표에 출처를 따로 적는다. 없는 실행은 '—'로 둔다.
"""
import csv
import json

import numpy as np

from src.track_b import report as R
from src.track_b.report import STAGES, f, table

OUT_NAME = "report.md"
EXCL = "__excl-Bidslab68-2"
A, B, AVG = ("track_a", "features-valbest"), ("track_b", "valbest"), ("integration", "avg")
BASE = ("baseline", "logreg")
FEAT_A, NOAUG, CTX0 = ("integration", "tcn-featA"), ("track_b", "tcn-noaug"), ("track_b", "tcn-ctx0")
ZERO = ("integration", "tcn-featA-zero")


def metrics(run, excl=False):
    track, model = run
    p = R.RES / track / f"{model}__both__4{EXCL if excl else ''}" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def per_subject(run):
    """피험자 → macro-F1. 평가 스크립트의 per_subject.csv."""
    track, model = run
    p = R.RES / track / f"{model}__both__4" / "per_subject.csv"
    if not p.exists():
        return None
    with open(p) as fh:
        return {r["subject"]: float(r["macro_f1"]) for r in csv.DictReader(fh)}


def fold_models(run):
    track, model = run
    p = R.RES.parent / "preds" / track / f"{model}__both__4.json"
    if not p.exists():
        return []
    return [fm["model"] for fm in json.loads(p.read_text()).get("fold_models", [])]


def comparison_row(family, radius):
    """트랙 A 비교표에서 4-class both, 전문가 라벨 학습 행 하나."""
    p = R.RES / "track_a" / "comparisons.csv"
    if not p.exists():
        return None
    with open(p) as fh:
        for r in csv.DictReader(fh):
            if (r["model"], r["input"], r["classes"], r["context_radius"], r["train_labels"]) == (
                    family, "both", "4", str(radius), "expert"):
                return {k: float(r[k]) for k in ("macro_f1", "kappa", "accuracy")}
    return None


def get(m, *keys):
    for k in keys:
        if m is None:
            return None
        m = m.get(k)
    return m


def score_cells(m):
    return [f(get(m, "macro_f1")), f(get(m, "kappa")), f(get(m, "accuracy")),
            *(f(get(m, "f1_per_class", s)) for s in STAGES)]


def signed(v, d=1):
    if v is None:
        return "—"
    if round(v, d) == 0:
        return f"{0:.{d}f}"
    return f"{v:+.{d}f}".replace("-", "−")


def picked(models):
    """fold별로 고른 모델 목록을 문장 조각으로."""
    if len(set(models)) == 1:
        return f"{len(models)}개 fold 모두 `{models[0]}`"
    return ", ".join(f"fold {i} `{x}`" for i, x in enumerate(models))


def diff(a, b):
    return None if a is None or b is None else a - b


SCORE_HEAD = ["macro-F1", "κ", "정확도", *(f"F1 {s}" for s in STAGES)]


# ---------------------------------------------------------------- 절

def families():
    rows = []

    def add(family, name, run):
        m = metrics(run)
        ps = get(m, "per_subject_macro_f1")
        rows.append([family, name, *score_cells(m),
                     "—" if not ps else f"{ps['mean']:.3f} ± {ps['std']:.3f}"])

    add("기준선", "로지스틱 회귀 `logreg`", BASE)
    add("①② 특징 기반", "`features-valbest`", A)
    for b in R.BACKBONES:
        add("③ 시퀀스", f"`{b}`", ("track_b", b))
    add("통합", "앙상블 `avg`", AVG)
    lines = ["## 1. 계열 간 비교 (4-class `both`, 5개 fold 평가 피험자 전체)", "",
             "계열 ③은 seed 0이다. 마지막 열은 피험자별 macro-F1의 평균 ± 표준편차.", ""]
    lines += table(["계열", "모델", *SCORE_HEAD, "피험자별 macro-F1"], rows)
    notes = []
    fa, fb = fold_models(A), fold_models(B)
    if fa:
        notes.append(f"- `features-valbest`가 fold별 검증 점수로 고른 모델: {picked(fa)}.")
    if fb:
        notes.append(f"- 앙상블에 낸 계열 ③의 `valbest`가 fold별 검증 점수로 고른 모델: {picked(fb)}."
                     + (f" 그래서 `{fb[0]}` 행과 같다." if len(set(fb)) == 1 else ""))
    return lines + ([""] + notes if notes else [])


def paired(run, ref):
    """피험자별 macro-F1 차이(run − ref): (높은 피험자 수, 전체, 평균, 표준편차)."""
    a, b = per_subject(run), per_subject(ref)
    if not a or not b or set(a) != set(b):
        return None
    d = np.array([a[s] - b[s] for s in sorted(a)])
    return int((d > 0).sum()), len(d), float(d.mean()), float(d.std(ddof=1))


def ensemble():
    rows = []
    for name, run in (("입력: 계열 ①② `features-valbest`", A), ("입력: 계열 ③ `valbest`", B),
                      ("확률 단순 평균 `avg`", AVG)):
        m = metrics(run)
        rows.append([name, *score_cells(m), signed(get(m, "time_error", "tst", "bias_min")),
                     f(get(m, "time_error", "tst", "mae_min"), 1)])
    lines = ["## 2. 앙상블", "",
             "두 계열의 확률을 가중치 없이 평균했다. 평가 점수를 보고 정한 값이 없다. 시간은 총 수면시간(분).", ""]
    lines += table(["", *SCORE_HEAD, "TST bias", "TST MAE"], rows)
    mb, mv = metrics(B), metrics(AVG)
    d = diff(get(mv, "macro_f1"), get(mb, "macro_f1"))
    if d is not None:
        lines += ["", f"- 앙상블 − 계열 ③: macro-F1 {signed(d, 3)}, κ {signed(diff(mv['kappa'], mb['kappa']), 3)}, "
                      f"정확도 {signed(diff(mv['accuracy'], mb['accuracy']), 3)}."]
        lines += ["- 단계별 F1 차이(앙상블 − 계열 ③): " + ", ".join(
            f"{s} {signed(mv['f1_per_class'][s] - mb['f1_per_class'][s], 3)}" for s in STAGES) + "."]
    p = paired(AVG, B)
    if p:
        lines += [f"- 피험자 {p[1]}명 중 {p[0]}명에서 앙상블의 macro-F1이 계열 ③보다 높다. "
                  f"피험자별 차이의 평균 {signed(p[2], 3)}, 표준편차 {p[3]:.3f}."]
    fb = fold_models(B)
    if fb and len(set(fb)) == 1:
        mean, sd, n = R.seed_stats(fb[0], "macro_f1")
        if sd is not None:
            lines += [f"- 참고: `{fb[0]}`의 seed {n}개 사이 macro-F1 표준편차는 {sd:.3f}이다(트랙 B E1)."]
    return lines


def seed_metrics(run):
    """seed 0, 1, 2 실행의 metrics. 없는 실행은 None."""
    return [metrics((run[0], run[1] + suffix)) for suffix in R.SEEDS]


def seed_stats(ms, key):
    """있는 seed 실행들의 (평균, 표준편차, 개수). 하나뿐이면 표준편차는 None."""
    vals = [m[key] for m in ms if m]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def seed_diffs(ms_a, ms_b, *keys):
    """seed별 차이(b − a). 한쪽이라도 없는 seed는 None."""
    return [diff(get(mb, *keys), get(ma, *keys)) for ma, mb in zip(ms_a, ms_b)]


def connect():
    lg0, lr0 = comparison_row("lgbm", 0), comparison_row("logreg", 0)
    ma, mf, mn, mc, mz = metrics(A), metrics(FEAT_A), metrics(NOAUG), metrics(CTX0), metrics(ZERO)
    rows = [
        ["특징 7개", "없음", "로지스틱 회귀 ᵃ", *score_cells(lr0)],
        ["특징 7개", "없음", "LightGBM ᵃ", *score_cells(lg0)],
        ["특징 7개", "±5 epoch 통계", "`features-valbest`", *score_cells(ma)],
        ["특징 7개", "밤 전체", "`tcn-featA`", *score_cells(mf)],
        ["없음(모두 0)", "밤 전체", "`tcn-featA-zero` ᵇ", *score_cells(mz)],
        ["5초 격자 신호", "±0", "`tcn-ctx0` ᶜ", *score_cells(mc)],
        ["5초 격자 신호", "밤 전체", "`tcn-noaug`", *score_cells(mn)],
    ]
    lines = ["## 3. 연결 실험", "",
             "트랙 A의 단일 epoch 특징 7개를 `tcn`의 epoch 인코더 자리에 `Linear + LayerNorm`으로 넣었다(`tcn-featA`). "
             "백본과 학습 규약은 `tcn-noaug`와 같다. 이 표는 seed 0이다.", "",
             "두 입력은 심박의 정규화가 다르다. 특징 7개의 심박은 bpm 값 그대로이고, "
             "5초 격자 신호의 심박은 밤 단위 z-score다.", ""]
    lines += table(["입력", "문맥", "모델", *SCORE_HEAD], rows)
    lines += ["", "- ᵃ 예측 파일이 저장소에 없어 `results/track_a/comparisons.csv`에서 읽었다. 단계별 F1은 없다.",
              "- ᵇ 대조군. `tcn-featA`에 특징을 모두 0으로 넣었다. 밤의 길이와 밤 안의 위치만으로 얻는 점수다.",
              "- ᶜ ±0 창의 가운데 epoch만 예측하도록 학습했고 묶음 결측 증강이 켜져 있다. "
              "심박의 밤 단위 정규화에는 밤 전체의 통계가 들어가므로 입력까지 문맥이 없는 것은 아니다."]
    f_feat, f_zero = get(mf, "macro_f1"), get(mz, "macro_f1")
    lines += [""]
    if f_feat is not None and lg0:
        lines += [f"- 같은 특징을 밤 전체를 보는 모델에 넣으면: macro-F1 {lg0['macro_f1']:.3f} → {f_feat:.3f} "
                  f"({signed(f_feat - lg0['macro_f1'], 3)})."]
    if f_feat is not None and get(ma, "macro_f1") is not None:
        lines += [f"- ±5 epoch 통계 대신 밤 전체를 보는 모델에 넣으면: {ma['macro_f1']:.3f} → {f_feat:.3f} "
                  f"({signed(f_feat - ma['macro_f1'], 3)})."]
    if f_zero is not None:
        lines += [f"- 이 폭이 모두 이웃 epoch 문맥의 효과는 아니다. 특징을 모두 0으로 넣어도 {f_zero:.3f}이다"
                  + (f"(±5 epoch 통계 모델은 {ma['macro_f1']:.3f})" if get(ma, "macro_f1") is not None else "")
                  + ". 밤 전체를 보는 모델은 밤 안의 위치도 쓴다."]

    sa, sn = seed_metrics(FEAT_A), seed_metrics(NOAUG)
    seed_rows = []
    for name, run, ms in (("`tcn-featA`", FEAT_A, sa), ("`tcn-noaug`", NOAUG, sn)):
        seed_rows.append([name, *(f(get(m, "macro_f1")) for m in ms), R.pm(*seed_stats(ms, "macro_f1")),
                          *(" / ".join(f(get(m, "f1_per_class", st)) for m in ms) for st in STAGES)])
    lines += ["", "밤 전체를 보는 두 모델의 seed별 결과. 단계별 F1은 seed 0 / 1 / 2 순서다.", ""]
    lines += table(["모델", *(f"seed {i}" for i in range(len(R.SEEDS))), "평균 ± 표준편차",
                    *(f"F1 {st}" for st in STAGES)], seed_rows)
    d = seed_diffs(sa, sn, "macro_f1")
    have = [x for x in d if x is not None]
    lines += [""]
    if have:
        line = ("- 밤 전체에서 입력만 바꾼 차이(`tcn-noaug` − `tcn-featA`, macro-F1): "
                + ", ".join(f"seed {i} {signed(x, 3)}" for i, x in enumerate(d) if x is not None))
        if len(have) > 1:
            line += f", 평균 {signed(float(np.mean(have)), 3)}"
        line += "."
        if len(have) > 1 and min(have) < 0 < max(have):
            line += " seed마다 부호가 다르다."
        lines += [line]
    if len(have) > 1:
        same = []
        for st in STAGES:
            ds = [x for x in seed_diffs(sa, sn, "f1_per_class", st) if x is not None]
            if len(ds) == len(have) and (min(ds) > 0 or max(ds) < 0):
                who = "`tcn-noaug`" if min(ds) > 0 else "`tcn-featA`"
                same.append(f"{st}: {who}가 높다({', '.join(signed(abs(x), 3) for x in ds)})")
        lines += ["- 단계별 F1에서 seed " + f"{len(have)}개 모두 같은 방향인 단계: " + ("; ".join(same) if same else "없음") + "."]
    p = paired(FEAT_A, NOAUG)
    if p:
        lines += [f"- seed 0에서 피험자 {p[1]}명 중 {p[0]}명은 `tcn-featA`가 `tcn-noaug`보다 높다. "
                  f"피험자별 차이의 평균 {signed(p[2], 3)}, 표준편차 {p[3]:.3f}."]
    return lines


RUNS = [("기준선 `logreg`", BASE), ("`features-valbest`", A),
        *((f"`{b}`", ("track_b", b)) for b in R.BACKBONES),
        ("앙상블 `avg`", AVG), ("`tcn-featA`", FEAT_A), ("`tcn-noaug`", NOAUG)]


def time_error():
    rows = []
    for name, run in RUNS:
        te = get(metrics(run), "time_error")
        tst = get(te, "tst")
        loa = "—" if not tst else f"{signed(tst['loa_low'])} ~ {signed(tst['loa_high'])}"
        rows.append([name, signed(get(tst, "bias_min")), f(get(tst, "mae_min"), 1), loa,
                     *(signed(get(te, s, "bias_min")) for s in STAGES)])
    lines = ["## 4. 시간 오차 (분, 밤 평균)", "",
             "bias는 예측 − 정답. 일치 한계는 bias ± 1.96 × 표준편차. TST는 총 수면시간.", ""]
    return lines + table(["모델", "TST bias", "TST MAE", "TST 일치 한계", *(f"{s} bias" for s in STAGES)], rows)


def sensitivity():
    rows = []
    for name, run in RUNS:
        m, x = metrics(run), metrics(run, excl=True)
        rows.append([name, f(get(m, "macro_f1")), f(get(x, "macro_f1")),
                     signed(diff(get(x, "macro_f1"), get(m, "macro_f1")), 3)])
    lines = ["## 5. 민감도: Bidslab68/2를 뺀 결과 (macro-F1)", "",
             "이 밤은 워치와 라벨 사이의 약 1시간 시차를 보정해 주 결과에 넣었다(docs/common/plan.md 3.2절).", ""]
    return lines + table(["모델", "253박", "252박", "차이"], rows)


def build():
    lines = ["# 통합 결과 (자동 생성: `uv run python -m src.integration.report`)", "",
             "지표는 평가 스크립트의 `metrics.json`과 `per_subject.csv`에서 읽었다. "
             "4-class, 입력 `both`, 5개 fold 평가 피험자 전체(평가 대상 215,914 epoch) 기준.", ""]
    for sec in (families, ensemble, connect, time_error, sensitivity):
        lines += sec() + [""]
    return "\n".join(lines)


def main():
    out = R.RES / "integration"
    out.mkdir(parents=True, exist_ok=True)
    text = build()
    (out / OUT_NAME).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
