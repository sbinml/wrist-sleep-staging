"""트랙 B 결과 정리: E1~E6 표, E4 문맥 곡선, E5 비용 표 (docs/track_b/plan.md 5절).

    uv run python -m src.track_b.report        → results/track_b/report.md, results/track_b/e4_context.png

지표는 평가 스크립트가 낸 results/{track}/{이름}/metrics.json에서만 읽는다(보고서 숫자 규칙).
비용(E5)은 run.py가 남긴 설정 JSON(preds/track_b/*.json)에서 읽는다. 없는 실행은 표에 '—'로 둔다.
"""
import json
from pathlib import Path

import numpy as np

RES = Path("results")
PREDS = Path("preds/track_b")
OUT = RES / "track_b"
BACKBONES = ["tcn", "bilstm", "transformer"]
SEEDS = ["", "-s1", "-s2"]
CTX = [0, 2, 5, 10, 20, 40, 80]
STAGES = ["Wake", "Light", "Deep", "REM"]
# 기본 팔레트(dataviz references/palette.md) 범주 1~3번, 고정 순서. 대비가 3:1 미만이라 선 끝에 이름을 직접 단다
COLORS = {"tcn": "#257de0", "bilstm": "#f47230", "transformer": "#00b894"}
MARKERS = {"tcn": "o", "bilstm": "s", "transformer": "^"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def metrics(model, inp="both", k=4, track="track_b"):
    p = RES / track / f"{model}__{inp}__{k}" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def config(model, inp="both", k=4):
    p = PREDS / f"{model}__{inp}__{k}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(v, d=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def mf1(model, inp="both", k=4):
    m = metrics(model, inp, k)
    return m and m["macro_f1"]


def kappa(model, inp="both", k=4):
    m = metrics(model, inp, k)
    return m and m["kappa"]


def seed_stats(b, key):
    vals = [metrics(b + s) for s in SEEDS]
    vals = [m[key] for m in vals if m]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def pm(mean, sd, n):
    if mean is None:
        return "—"
    return f"{mean:.3f} ± {sd:.3f}" if sd is not None else f"{mean:.3f} (n={n})"


# ---------------------------------------------------------------- 표

def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def e1():
    base = metrics("logreg", track="baseline")
    rows = []
    for b in BACKBONES:
        m0 = metrics(b)
        rows.append([f"`{b}`", pm(*seed_stats(b, "macro_f1")), pm(*seed_stats(b, "kappa")),
                     pm(*seed_stats(b, "accuracy")), *(f(m0 and m0["f1_per_class"][s]) for s in STAGES)])
    rows.append(["기준선 logreg", f(base and base["macro_f1"]), f(base and base["kappa"]), f(base and base["accuracy"]),
                 *(f(base and base["f1_per_class"][s]) for s in STAGES)])
    lines = ["## E1 주 결과 (4-class `both`, 밤 전체)", "",
             "macro-F1·κ·정확도는 seed 0·1·2의 평균 ± 표준편차, 단계별 F1은 seed 0.", ""]
    lines += table(["모델", "macro-F1", "κ", "정확도", *(f"F1 {s}" for s in STAGES)], rows)
    ex = [(b, metrics(b), json.loads(p.read_text()) if (p := RES / "track_b" / f"{b}__both__4__excl-Bidslab68-2" / "metrics.json").exists() else None)
          for b in BACKBONES]
    lines += ["", "Bidslab68/2를 뺀 결과(seed 0): " + ", ".join(
        f"`{b}` {f(m and m['macro_f1'])} → {f(x and x['macro_f1'])}" for b, m, x in ex) + "."]
    return lines


def e2():
    rows = []
    for b in BACKBONES:
        both, noaug = mf1(b), mf1(f"{b}-noaug")
        rows.append([f"`{b}`", f(mf1(b, "hr")), f(mf1(b, "acc")), f(noaug), f(both),
                     f(both - noaug if both is not None and noaug is not None else None, 3)])
    lines = ["## E2 입력 조합 (4-class, seed 0, macro-F1)", "",
             "입력 비교는 증강이 없는 세 열(`hr`, `acc`, `both` 증강 없음)끼리 한다. 마지막 열은 증강의 효과(E1 − `-noaug`).", ""]
    return lines + table(["모델", "`hr`", "`acc`", "`both` 증강 없음", "`both` (E1)", "증강 효과"], rows)


def e3():
    rows = []
    for b in BACKBONES:
        rows.append([f"`{b}`", *(f"{f(mf1(b, k=k))} / {f(kappa(b, k=k))}" for k in (2, 3, 4, 5))])
    base = [metrics("logreg", k=k, track="baseline") for k in (2, 3, 4, 5)]
    if any(base):
        rows.append(["기준선 logreg", *(f"{f(m and m['macro_f1'])} / {f(m and m['kappa'])}" for m in base)])
    lines = ["## E3 클래스 수 (`both`, seed 0, macro-F1 / κ)", ""]
    return lines + table(["모델", "K = 2", "K = 3", "K = 4 (E1)", "K = 5"], rows)


def e4():
    rows = []
    for b in BACKBONES:
        rows.append([f"`{b}`", *(f(mf1(f"{b}-ctx{c}")) for c in CTX), f(mf1(b))])
    lines = ["## E4 문맥 길이 (4-class `both`, seed 0, macro-F1)", "",
             "±k epoch 창의 가운데 epoch만 예측한다. 마지막 열은 밤 전체(E1)로, 학습 방식이 달라(모든 위치에 손실) 따로 표시한다.", "",
             "![E4 문맥 곡선](e4_context.png)", ""]
    lines += table(["모델", *(f"±{c} ({c / 2:g}분)" for c in CTX), "밤 전체"], rows)
    rows = []
    for b in BACKBONES:
        def tst(model):
            m = metrics(model)
            return m and m["time_error"]["tst"]["mae_min"]
        rows.append([f"`{b}`", *(f(tst(f"{b}-ctx{c}"), 1) for c in CTX), f(tst(b), 1)])
    lines += ["", "같은 실행의 총 수면시간 MAE(분, 6절 '문맥과 시간 오차'):", ""]
    return lines + table(["모델", *(f"±{c}" for c in CTX), "밤 전체"], rows)


def e5():
    rows = []
    for b in BACKBONES:
        cs = [c for s in SEEDS if (c := config(b + s))]
        if not cs:
            rows.append([f"`{b}`"] + ["—"] * 6)
            continue
        c = cs[0]
        best = np.mean([fd["best_epoch"] for c_ in cs for fd in c_["folds"]])
        rows.append([f"`{b}`", f"{c['n_params']:,}", f"{c['weight_bytes'] / 1e6:.2f}",
                     f"{np.mean([c_['train_sec_total'] for c_ in cs]):.0f}",
                     f"{np.mean([c_['infer_sec_total'] for c_ in cs]):.2f}", f"{best:.0f}", len(cs)])
    lines = ["## E5 비용 (E1 설정 JSON)", "",
             f"장치: {config('tcn')['device'] if config('tcn') else '—'} (RTX 5070 Ti). 학습·추론 시간은 5개 fold 합, seed 평균. "
             "추론은 평가 피험자 전체(218,277 epoch) 예측 시간.", ""]
    return lines + table(["모델", "파라미터", "가중치(MB)", "학습(초)", "추론(초)", "평균 최고 epoch", "seed 수"], rows)


def e6():
    rows = []
    base = metrics("logreg", track="baseline")
    for name, m in [("기준선 logreg (balanced)", base)] + [
            (f"`{b}`{s}", metrics(b + s)) for b in BACKBONES for s in ("", "-wce")]:
        if not m:
            continue
        te = m["time_error"]
        rows.append([name, f(m["macro_f1"]), f(m["kappa"]),
                     *(f"{te[s]['bias_min']:+.1f}" for s in ["tst"] + STAGES)])
    lines = ["## E6 손실 변형 (클래스 가중치, seed 0)", "",
             "`-wce`는 `w_c = N / (K · N_c)`. 시간 bias는 예측 − 정답(분, 밤 평균).", ""]
    return lines + table(["모델", "macro-F1", "κ", "TST bias", *(f"{s} bias" for s in STAGES)], rows)


# ---------------------------------------------------------------- 그림

def plot_e4(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if any("Noto Sans CJK KR" in f_.name for f_ in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    xs = list(range(len(CTX)))
    x_night = len(CTX) + 0.6
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    any_data = False
    ends = {}
    for b in BACKBONES:
        ys = [mf1(f"{b}-ctx{c}") for c in CTX]
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if pts:
            any_data = True
            ax.plot(*zip(*pts), color=COLORS[b], linewidth=2, marker=MARKERS[b], markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ends[b] = pts[-1]
        night = mf1(b)
        if night is not None:  # 밤 전체: 학습 방식이 달라 선으로 잇지 않고 속이 빈 표시
            ax.plot([x_night], [night], linestyle="none", marker=MARKERS[b], markersize=7,
                    markerfacecolor="white", markeredgecolor=COLORS[b], markeredgewidth=2, zorder=3)
    # 선 끝 이름: 값 순서대로 쌓고 최소 간격을 둬 겹치지 않게
    gap = 0.012
    prev = None
    for b, (x, y) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        ty = y if prev is None else max(y, prev + gap)
        prev = ty
        ax.annotate(b, (x, y), xytext=(x + 0.15, ty), textcoords="data", va="center", color=TEXT, fontsize=9)
    if ends:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=COLORS[b], marker=MARKERS[b], linewidth=2, markersize=6,
                          markeredgecolor="white", label=b) for b in BACKBONES if b in ends]
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="white",
                              markeredgecolor=TEXT2, markeredgewidth=2, label="밤 전체 학습(E1)"))
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 0.12), frameon=False, fontsize=8, labelcolor=TEXT)
    base = metrics("logreg", track="baseline")
    if base:
        ax.axhline(base["macro_f1"], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate("기준선 logreg", (0, base["macro_f1"]), xytext=(0, 4), textcoords="offset points",
                    color=TEXT2, fontsize=8)
    ax.axvline(len(CTX) - 0.2, color=GRID, linewidth=1)
    ax.set_xticks(xs + [x_night], [f"±{c}\n{c / 2:g}분" for c in CTX] + ["밤 전체\n(E1)"], color=TEXT2, fontsize=8)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8)
    ax.set_xlim(-0.4, x_night + 0.9)
    ax.set_ylabel("macro-F1 (5개 fold 평가)", color=TEXT, fontsize=9)
    ax.set_title("E4 문맥 길이: 백본이 보는 ±k epoch (4-class, both, seed 0)", color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return any_data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_e4(OUT / "e4_context.png")
    lines = ["# 트랙 B 결과 (자동 생성: `uv run python -m src.track_b.report`)", "",
             "지표는 모두 평가 스크립트의 `metrics.json`에서 읽었다. 5개 fold 평가 피험자 전체(218,277 epoch) 기준. "
             "설정과 검사 기록은 `docs/track_b/plan.md`, `results/track_b/checks.md`.", ""]
    for sec in (e1, e2, e3, e4, e5, e6):
        lines += sec() + [""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
