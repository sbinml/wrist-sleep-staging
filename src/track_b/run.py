"""5개 fold 실행 → preds/track_b/{모델}__{입력}__{K}.parquet (docs/track_b/plan.md 5절).

    uv run --group track_b python -m src.track_b.run --model tcn --input both --k 4
    uv run --group track_b python -m src.track_b.run --model tcn-s1 tcn-s2 --evaluate

모델 이름의 변형: -s{n} → seed n, -noaug → 증강 끔, -wce → 클래스 가중치(E6).
fold별 결과(preds/track_b/_folds/…)도 남긴다. --evaluate면 저장 뒤 평가 스크립트를 돈다.
"""
import argparse
import subprocess
import sys
import time

import pandas as pd

import src.track_b  # noqa: F401
from src.common import io
from src.common.preds import save_preds
from src.track_b import data as D
from src.track_b.train import Config, default_device, hparams, parse_model_seed, save_fold, train_fold

SUMMARY_KEYS = ["fold", "best_epoch", "val_macro_f1", "epochs_run", "train_sec", "infer_sec", "steps_per_epoch",
                "n_params", "weight_bytes", "n_aug_nights", "n_test_rows", "standardizer"]


def make_config(model, inp, k, max_epochs=100):
    return Config(model=model, inp=inp, k=k, seed=parse_model_seed(model), max_epochs=max_epochs,
                  class_weight="wce" in model.split("-")[1:])


def run(cfg, nights=None, log=print):
    nights = nights if nights is not None else D.load_nights()
    device = default_device()
    folds = sorted(io.load_folds().fold.unique())
    parts, splits, per_fold = [], [], []
    t0 = time.time()
    for fold in folds:
        log(f"--- {cfg.name} fold {fold}")
        pred, info, model = train_fold(int(fold), cfg, nights, device, log=lambda *_: None)
        _, info = save_fold(pred, info, model, cfg, int(fold))
        parts.append(pred)
        splits.append(info["split"])
        per_fold.append({k: info[k] for k in SUMMARY_KEYS})
        log(f"    best epoch {info['best_epoch']}, val macro-F1 {info['val_macro_f1']:.4f}, "
            f"학습 {info['train_sec']:.0f}초, 추론 {info['infer_sec']:.2f}초")
    df = pd.concat(parts, ignore_index=True)
    path = save_preds(df, track="track_b", model=cfg.model, inp=cfg.inp, k=cfg.k, config=dict(
        seed=cfg.seed, splits=splits, hparams=hparams(cfg), device=str(device),
        n_params=per_fold[0]["n_params"], weight_bytes=per_fold[0]["weight_bytes"],
        train_sec_total=round(sum(f["train_sec"] for f in per_fold), 1),
        infer_sec_total=round(sum(f["infer_sec"] for f in per_fold), 2),
        wall_sec=round(time.time() - t0, 1), folds=per_fold,
        cache=str(io.cache_dir()), folds_file=str(io.folds_path()),
    ))
    log(f"{path} ({len(df)}행, {time.time() - t0:.0f}초)")
    return path


def evaluate(path, exclude=None):
    cmd = [sys.executable, "-m", "src.common.evaluate", str(path)]
    if exclude:
        cmd += ["--exclude-nights", *exclude]
    return subprocess.run(cmd).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["tcn"])
    ap.add_argument("--input", default="both", choices=list(D.INPUT_CHANNELS))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--evaluate", action="store_true", help="저장 뒤 평가(4-class both면 Bidslab68/2 제외판도)")
    a = ap.parse_args()
    nights = D.load_nights()
    rc = 0
    for model in a.model:
        path = run(make_config(model, a.input, a.k, a.max_epochs), nights)
        if a.evaluate:
            rc |= evaluate(path)
            if a.input == "both" and a.k == 4:
                rc |= evaluate(path, ["Bidslab68/2"])
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
