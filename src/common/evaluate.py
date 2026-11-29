"""예측 파일 하나를 검사하고 지표·그림을 낸다. 보고서의 숫자는 모두 여기서 나온 것만 쓴다.

    uv run python -m src.common.evaluate preds/baseline/logreg__both__4.parquet

출력: results/{track}/{이름}/
    metrics.json        macro-F1, κ, 정확도, 단계별 F1, 혼동행렬, 수면시간 오차 요약
    confusion.png       혼동행렬(행 정규화)
    per_subject.csv/png 피험자별 macro-F1
    per_night_time.csv  밤별 총 수면시간·단계별 시간(분), 정답과 예측
    bland_altman_tst.png

형식 검사(하나라도 실패하면 PredFileError):
    열·K, 확률 합, 키 집합 = 캐시 전체(누락·여분·중복 없음), y_true = to_k(label_expert, K),
    fold = folds.csv, 설정 JSON의 splits가 있으면 학습·평가 피험자 교집합 없음

민감도 분석: --exclude-nights Bidslab68/2 처럼 주면 형식 검사는 전체로 하고, 지표만 그 밤을 빼고 낸다.
결과는 results/{track}/{이름}__excl-{밤들}/ 에 따로 저장된다.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score  # noqa: E402

from src.common import io  # noqa: E402
from src.common.labels import CLASS_NAMES, UNKNOWN, to_k  # noqa: E402
from src.common.preds import KEY_COLS, parse_pred_name, prob_cols  # noqa: E402
from src.common.split import check_disjoint  # noqa: E402

EPOCH_MIN = 0.5


class PredFileError(ValueError):
    pass


# ---------------------------------------------------------------- 형식 검사

def validate(df, k, config=None):
    """형식 검사. 통과하면 경고 목록을 돌려준다."""
    warnings = []
    need = KEY_COLS + ["fold", "y_true"] + prob_cols(k)
    missing = set(need) - set(df.columns)
    if missing:
        raise PredFileError(f"빠진 열: {sorted(missing)}")
    extra_p = [c for c in df.columns if c.startswith("p_") and c not in prob_cols(k)]
    if extra_p:
        raise PredFileError(f"K={k}인데 확률 열이 더 있다: {extra_p}")

    P = df[prob_cols(k)].to_numpy(np.float64)
    if not np.isfinite(P).all() or (P < -1e-6).any() or (P > 1 + 1e-6).any():
        raise PredFileError("확률에 NaN/inf 또는 [0,1] 밖의 값이 있다")
    if np.abs(P.sum(1) - 1).max() > 1e-3:
        raise PredFileError(f"확률 합이 1이 아니다(최대 오차 {np.abs(P.sum(1) - 1).max():.4f})")

    dup = df.duplicated(KEY_COLS).sum()
    if dup:
        raise PredFileError(f"(subject, night, epoch) 중복 {dup}행")

    exp = io.load_expert_labels()
    keys = df[KEY_COLS].astype({"night": int, "epoch": int})
    m = exp.merge(keys.assign(_in_pred=1), on=KEY_COLS, how="outer", indicator=True)
    n_missing = int((m._merge == "left_only").sum())
    n_extra = int((m._merge == "right_only").sum())
    if n_missing or n_extra:
        ex = m.loc[m._merge != "both", KEY_COLS + ["_merge"]].head(5).to_dict("records")
        raise PredFileError(f"키 집합이 캐시와 다르다: 누락 {n_missing}행, 여분 {n_extra}행. 예: {ex}")

    chk = df.merge(exp, on=KEY_COLS, how="left")
    want = to_k(chk["label_expert"].to_numpy(), k)
    bad = int((chk["y_true"].to_numpy() != want).sum())
    if bad:
        raise PredFileError(f"y_true가 전문가 라벨의 {k}단계 변환과 다른 행 {bad}개")

    folds = io.load_folds().set_index("subject")["fold"]
    f_exp = df["subject"].map(folds)
    if f_exp.isna().any():
        raise PredFileError("folds.csv에 없는 피험자가 있다")
    bad = int((df["fold"].to_numpy() != f_exp.to_numpy()).sum())
    if bad:
        raise PredFileError(f"fold가 folds.csv와 다른 행 {bad}개")

    splits = (config or {}).get("splits")
    if splits:
        for sp in splits:
            try:
                check_disjoint(sp["train"], sp.get("val", []), sp["test"])
            except AssertionError as e:
                raise PredFileError(f"fold {sp['fold']} 학습 누수: {e}") from None
            truth = set(folds.index[folds == int(sp["fold"])])
            if set(sp["test"]) != truth:
                raise PredFileError(f"fold {sp['fold']}의 평가 피험자가 folds.csv와 다르다")
        if {int(sp["fold"]) for sp in splits} != set(folds.unique()):
            raise PredFileError("설정 JSON의 splits가 모든 fold를 담고 있지 않다")
    else:
        warnings.append("설정 JSON에 splits가 없어 학습 누수를 확인하지 못했다")
    return warnings


# ---------------------------------------------------------------- 지표

def classification_metrics(y, yhat, k):
    labels = list(range(k))
    cm = confusion_matrix(y, yhat, labels=labels)
    return dict(
        n_epochs=int(len(y)),
        macro_f1=float(f1_score(y, yhat, labels=labels, average="macro", zero_division=0)),
        kappa=float(cohen_kappa_score(y, yhat, labels=labels)),
        accuracy=float(accuracy_score(y, yhat)),
        f1_per_class=dict(zip(CLASS_NAMES[k], map(float, f1_score(y, yhat, labels=labels, average=None, zero_division=0)))),
        confusion=cm.tolist(),
    )


def per_subject_f1(df):
    """피험자별 macro-F1. 그 피험자의 정답·예측에 나온 클래스만으로 평균한다."""
    rows = []
    for s, g in df.groupby("subject"):
        rows.append(dict(subject=s, fold=int(g.fold.iloc[0]), n_epochs=len(g),
                         macro_f1=f1_score(g.y_true, g.y_pred, average="macro", zero_division=0),
                         kappa=cohen_kappa_score(g.y_true, g.y_pred) if g.y_true.nunique() > 1 else np.nan))
    return pd.DataFrame(rows)


def per_night_time(df, k):
    """정답이 알려진 같은 epoch 집합에서 정답과 예측의 시간(분)을 각각 센다. 클래스 0이 Wake."""
    rows = []
    for (s, n), g in df.groupby(["subject", "night"]):
        r = dict(subject=s, night=int(n), n_known=len(g))
        r["tst_true"] = float((g.y_true != 0).sum() * EPOCH_MIN)
        r["tst_pred"] = float((g.y_pred != 0).sum() * EPOCH_MIN)
        for c, name in enumerate(CLASS_NAMES[k]):
            r[f"{name}_true"] = float((g.y_true == c).sum() * EPOCH_MIN)
            r[f"{name}_pred"] = float((g.y_pred == c).sum() * EPOCH_MIN)
        rows.append(r)
    return pd.DataFrame(rows)


def time_error_summary(t, k):
    out = {}
    for name in ["tst"] + CLASS_NAMES[k]:
        err = t[f"{name}_pred"] - t[f"{name}_true"]
        sd = float(err.std(ddof=1))
        out[name] = dict(bias_min=float(err.mean()), mae_min=float(err.abs().mean()), sd_min=sd,
                         loa_low=float(err.mean() - 1.96 * sd), loa_high=float(err.mean() + 1.96 * sd))
    return out


# ---------------------------------------------------------------- 그림

def plot_confusion(cm, names, path, title):
    cm = np.asarray(cm, float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 2, 1.2 * len(names) + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_subject(ps, path, title):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.boxplot(ps.macro_f1.dropna(), widths=0.5)
    ax.scatter(np.random.default_rng(0).normal(1, 0.04, len(ps)), ps.macro_f1, s=10, alpha=0.6)
    ax.set_xticks([1], ["subjects"])
    ax.set_ylabel("macro-F1")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bland_altman(t, path, title):
    mean = (t.tst_true + t.tst_pred) / 2
    diff = t.tst_pred - t.tst_true
    b, sd = diff.mean(), diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(mean, diff, s=10, alpha=0.6)
    for y, ls in [(b, "-"), (b + 1.96 * sd, "--"), (b - 1.96 * sd, "--")]:
        ax.axhline(y, ls=ls, color="gray", lw=1)
    ax.set_xlabel("Mean TST (min)")
    ax.set_ylabel("Pred − True TST (min)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 실행

def parse_nights(specs):
    """['Bidslab68/2'] → [('Bidslab68', 2)]"""
    out = []
    for spec in specs or []:
        s, n = spec.split("/")
        out.append((s, int(n)))
    return out


def evaluate(pred_path, results_root="results", plots=True, exclude_nights=()):
    pred_path = Path(pred_path)
    exclude = parse_nights(exclude_nights) if exclude_nights and isinstance(next(iter(exclude_nights)), str) else list(exclude_nights)
    model, inp, k = parse_pred_name(pred_path)
    track = pred_path.parent.name
    cfg_path = pred_path.with_suffix(".json")
    config = json.loads(cfg_path.read_text()) if cfg_path.exists() else None

    df = pd.read_parquet(pred_path)
    warnings = validate(df, k, config)
    if config is None:
        warnings.append("설정 JSON이 없다")

    if exclude:
        keys = set(zip(df.subject, df.night.astype(int)))
        missing = [e for e in exclude if e not in keys]
        if missing:
            raise PredFileError(f"제외할 밤이 예측 파일에 없다: {missing}")
        drop = pd.Series(list(zip(df.subject, df.night.astype(int))), index=df.index).isin(exclude)
        df = df[~drop].copy()

    df["y_pred"] = df[prob_cols(k)].to_numpy().argmax(1)
    known = df[df.y_true != UNKNOWN].copy()

    m = classification_metrics(known.y_true.to_numpy(), known.y_pred.to_numpy(), k)
    ps = per_subject_f1(known)
    t = per_night_time(known, k)
    m.update(
        file=str(pred_path), track=track, model=model, input=inp, k=k,
        n_rows=int(len(df)), n_unknown=int((df.y_true == UNKNOWN).sum()),
        per_subject_macro_f1=dict(mean=float(ps.macro_f1.mean()), std=float(ps.macro_f1.std(ddof=1)),
                                  median=float(ps.macro_f1.median()), min=float(ps.macro_f1.min()),
                                  max=float(ps.macro_f1.max())),
        time_error=time_error_summary(t, k),
        excluded_nights=[f"{s}/{n}" for s, n in exclude],
        warnings=warnings,
    )

    name = pred_path.stem + ("__excl-" + "+".join(f"{s}-{n}" for s, n in exclude) if exclude else "")
    out = Path(results_root) / track / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2))
    ps.to_csv(out / "per_subject.csv", index=False)
    t.to_csv(out / "per_night_time.csv", index=False)
    if plots:
        title = f"{track}/{name}"
        plot_confusion(m["confusion"], CLASS_NAMES[k], out / "confusion.png", title)
        plot_per_subject(ps, out / "per_subject.png", title)
        plot_bland_altman(t, out / "bland_altman_tst.png", title)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--results", default="results")
    ap.add_argument("--exclude-nights", nargs="*", default=[], metavar="SUBJECT/NIGHT",
                    help="민감도 분석용. 형식 검사 후 지표에서만 뺄 밤 (예: Bidslab68/2)")
    a = ap.parse_args()
    ok = True
    for p in a.preds:
        try:
            m = evaluate(p, a.results, exclude_nights=a.exclude_nights)
        except PredFileError as e:
            print(f"[실패] {p}: {e}", file=sys.stderr)
            ok = False
            continue
        tag = f" (제외: {', '.join(m['excluded_nights'])})" if m["excluded_nights"] else ""
        print(f"{p}{tag}: macro-F1 {m['macro_f1']:.4f}  κ {m['kappa']:.4f}  acc {m['accuracy']:.4f}  "
              f"피험자별 F1 {m['per_subject_macro_f1']['mean']:.3f}±{m['per_subject_macro_f1']['std']:.3f}  "
              f"TST bias {m['time_error']['tst']['bias_min']:+.1f}분")
        for w in m["warnings"]:
            print(f"  [경고] {w}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
