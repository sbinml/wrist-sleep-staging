"""통합 결과표 검사: 숫자가 평가 산출물에서만 오고, 없는 실행은 '—'로 남는다."""
import json

import pytest

from src.integration import report as IR
from src.track_b import report as R

STAGES = ["Wake", "Light", "Deep", "REM"]


def write_run(root, track, model, f1, subj, excl=None, tst_bias=1.0):
    d = root / "results" / track / f"{model}__both__4{IR.EXCL if excl is not None else ''}"
    d.mkdir(parents=True)
    te = {k: dict(bias_min=tst_bias, mae_min=10.0, sd_min=5.0, loa_low=tst_bias - 9.8, loa_high=tst_bias + 9.8)
          for k in ["tst"] + STAGES}
    m = dict(macro_f1=excl if excl is not None else f1, kappa=f1 - 0.1, accuracy=f1 + 0.01,
             f1_per_class={s: f1 for s in STAGES}, time_error=te,
             per_subject_macro_f1=dict(mean=sum(subj) / len(subj), std=0.05))
    (d / "metrics.json").write_text(json.dumps(m))
    if excl is None:
        rows = "\n".join(f"S{i},0,100,{v},0.1" for i, v in enumerate(subj))
        (d / "per_subject.csv").write_text("subject,fold,n_epochs,macro_f1,kappa\n" + rows + "\n")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RES", tmp_path / "results")
    write_run(tmp_path, "track_a", "features-valbest", 0.4111, [0.40, 0.41, 0.42])
    write_run(tmp_path, "track_b", "valbest", 0.6222, [0.60, 0.62, 0.64], tst_bias=9.87)
    write_run(tmp_path, "track_b", "tcn", 0.6222, [0.60, 0.62, 0.64])
    write_run(tmp_path, "integration", "avg", 0.6111, [0.61, 0.61, 0.63], tst_bias=-0.04)
    write_run(tmp_path, "integration", "avg", 0.6111, [0.61], excl=0.6131)
    write_run(tmp_path, "integration", "tcn-featA", 0.5556, [0.50, 0.55, 0.60])
    write_run(tmp_path, "track_b", "tcn-noaug", 0.5777, [0.52, 0.54, 0.61])
    (tmp_path / "results" / "track_a" / "comparisons.csv").write_text(
        "model,input,classes,context_radius,train_labels,scored_epochs,macro_f1,kappa,accuracy\n"
        "lgbm,both,4,0,expert,10,0.3333,0.1,0.34\n"
        "lgbm,both,4,5,expert,10,0.9999,0.9,0.99\n"
        "lgbm,both,4,0,auto,10,0.8888,0.8,0.88\n")
    preds = tmp_path / "preds" / "track_b"
    preds.mkdir(parents=True)
    (preds / "valbest__both__4.json").write_text(json.dumps(
        {"fold_models": [{"fold": i, "model": "tcn"} for i in range(5)]}))
    return tmp_path


def test_numbers_come_from_metrics_files(tree):
    text = IR.build()
    assert "| ①② 특징 기반 | `features-valbest` | 0.411 | 0.311 | 0.421 |" in text
    assert "| 통합 | 앙상블 `avg` | 0.611 |" in text
    assert "5개 fold 모두 `tcn`" in text


def test_missing_runs_are_dashes_not_errors(tree):
    text = IR.build()
    row = next(ln for ln in text.splitlines() if ln.startswith("| ③ 시퀀스 | `bilstm`"))
    assert set(row.split("|")[3:-1]) == {" — "}
    assert "로지스틱 회귀 ᵃ | — |" in text  # 비교표에 없는 행


def test_ensemble_difference_and_paired_subjects(tree):
    text = IR.build()
    assert "앙상블 − 계열 ③: macro-F1 −0.011" in text
    # 피험자별 차이: +0.01, −0.01, −0.01 → 1명만 높다
    assert "피험자 3명 중 1명에서 앙상블" in text
    assert IR.paired(IR.AVG, IR.B)[:2] == (1, 3)


def test_connect_uses_context_free_expert_row_only(tree):
    text = IR.build()
    assert "0.333 → 0.556 (+0.222)" in text       # 문맥 없는 LightGBM(전문가 라벨) → tcn-featA
    assert "seed 0 +0.022." in text               # tcn-noaug − tcn-featA, seed 0뿐이면 평균을 적지 않는다
    assert "1.000" not in text and "0.889" not in text  # 문맥 ±5 행과 자동 라벨 행은 쓰지 않는다


def test_connect_without_extra_runs_leaves_dashes(tree):
    text = IR.build()
    zero = next(ln for ln in text.splitlines() if "`tcn-featA-zero`" in ln and ln.startswith("| 없음"))
    assert set(zero.split("|")[4:-1]) == {" — "}
    assert "모두 0으로 넣어도" not in text         # 대조군 실행이 없으면 그 문장도 없다
    row = next(ln for ln in text.splitlines() if ln.startswith("| `tcn-featA` | 0.556 |"))
    assert row.split("|")[3:6] == [" — ", " — ", " 0.556 (n=1) "]
    assert "같은 방향인 단계" not in text and "부호가 다르다" not in text


def test_connect_seed_table_and_zero_control(tree):
    write_run(tree, "integration", "tcn-featA-zero", 0.4444, [0.44, 0.44, 0.45])
    for model, vals in (("tcn-featA", (0.5600, 0.5700)), ("tcn-noaug", (0.5500, 0.5800))):
        track = "integration" if model == "tcn-featA" else "track_b"
        for i, v in enumerate(vals, 1):
            write_run(tree, track, f"{model}-s{i}", v, [v, v, v])
    # Wake만 seed 셋 모두 tcn-noaug가 높게 만든다
    for track, model, wake in (("integration", "tcn-featA", (0.50, 0.50, 0.50)), ("track_b", "tcn-noaug", (0.52, 0.53, 0.54))):
        for suffix, w in zip(R.SEEDS, wake):
            p = tree / "results" / track / f"{model}{suffix}__both__4" / "metrics.json"
            m = json.loads(p.read_text())
            m["f1_per_class"]["Wake"] = w
            p.write_text(json.dumps(m))
    text = IR.build()
    assert "| 없음(모두 0) | 밤 전체 | `tcn-featA-zero` ᵇ | 0.444 |" in text
    assert "모두 0으로 넣어도 0.444이다(±5 epoch 통계 모델은 0.411)" in text
    assert "| `tcn-featA` | 0.556 | 0.560 | 0.570 | 0.562 ± 0.007 | 0.500 / 0.500 / 0.500 |" in text
    assert "seed 0 +0.022, seed 1 −0.010, seed 2 +0.010, 평균 +0.007. seed마다 부호가 다르다." in text
    assert "같은 방향인 단계: Wake: `tcn-noaug`가 높다(+0.020, +0.030, +0.040)." in text


def test_sign_formatting():
    assert IR.signed(-0.0001, 3) == "0.000"
    assert IR.signed(0.0123, 3) == "+0.012"
    assert IR.signed(-24.37) == "−24.4"
    assert IR.signed(None) == "—"


def test_sensitivity_row_reads_excluded_metrics(tree):
    row = next(ln for ln in IR.build().splitlines() if ln.startswith("| 앙상블 `avg` | 0.611 | 0.613"))
    assert row.endswith("| +0.002 |")
