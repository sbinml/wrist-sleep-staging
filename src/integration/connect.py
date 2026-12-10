"""연결 실험: 트랙 A의 epoch 특징을 트랙 B의 시퀀스 모델에 넣는다
(docs/common/plan.md 4.4절, docs/track_b/plan.md 7절).

    uv run --group track_b python -m src.integration.connect --evaluate
    → preds/integration/tcn-featA__both__4.parquet + .json

입력은 트랙 A가 넘긴 단일 epoch 특징 테이블이다(data/track_a/track_a_epoch_features.parquet,
표준화 전 값, 결측은 NaN). 시퀀스 모델의 epoch 인코더(conv) 자리에 Linear + LayerNorm을 두고 백본과
학습 규약은 트랙 B의 것을 그대로 쓴다. 같은 특징을 밤 전체를 보는 모델에 넣으면 얼마나 오르는지 본다.
오른 폭에는 이웃 epoch 문맥 말고 밤 안의 위치 정보도 들어 있다(README의 연결 실험 절).

- 값 열 5개: fold마다 학습 피험자의 중앙값으로 NaN을 채운 뒤 학습 피험자의 평균·표준편차로 표준화한다.
- 결측 표시 열 2개(hr_missing, acc_missing): 테이블의 0/1 값을 그대로 붙인다.
- 묶음 결측 증강은 끈다(모델 이름의 -featA). 비교 대상은 preds/track_b/tcn-noaug__both__4다.

모델 이름의 변형: -s{n} → seed n, -zero → 대조군(특징을 모두 0으로 넣는다. 밤의 길이와 위치만 남는다).

    uv run --group track_b python -m src.integration.connect --model tcn-featA-s1 tcn-featA-s2 tcn-featA-zero --evaluate
"""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import src.track_b  # noqa: F401  (CUBLAS_WORKSPACE_CONFIG)
from src.common import io
from src.common.preds import KEY_COLS, save_preds
from src.track_b.data import Night
from src.track_b.models import BACKBONES, D_ENC, backbone_name
from src.track_b.train import Config, default_device, hparams, parse_model_seed, train_fold

TABLE = Path("data/track_a/track_a_epoch_features.parquet")
CKPT_DIR = Path("checkpoints/integration")
VALUE_COLS = ["hr_mean", "hr_std", "acc_mag_mean", "acc_mag_std", "angle_change"]
FLAG_COLS = ["hr_missing", "acc_missing"]
FEATURE_COLS = VALUE_COLS + FLAG_COLS   # Night.x의 열 순서
N_VALUE = len(VALUE_COLS)
SUMMARY_KEYS = ["fold", "best_epoch", "val_macro_f1", "epochs_run", "train_sec", "infer_sec", "steps_per_epoch",
                "n_params", "n_aug_nights", "n_test_rows", "standardizer"]


def load_feature_nights(table=TABLE):
    """특징 테이블 + 공통 캐시의 전문가 라벨 → 밤 목록. Night.x는 (n_epoch, 7) float32, NaN 그대로."""
    df = pd.read_parquet(table)
    missing = set(KEY_COLS + FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"특징 테이블에 빠진 열: {sorted(missing)}")
    flags = df[FLAG_COLS].to_numpy()
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("결측 표시 열에 0/1이 아닌 값이 있다")
    groups = {key: g for key, g in df.sort_values(KEY_COLS).groupby(KEY_COLS[:2], sort=False)}
    out, n_rows = [], 0
    for s, n in io.list_nights():
        g = groups.get((s, int(n)))
        with np.load(io.cache_dir() / s / f"{int(n)}.npz") as z:
            lab = z["label_expert"]
        if g is None or len(g) != len(lab) or not np.array_equal(g["epoch"].to_numpy(), np.arange(1, len(lab) + 1)):
            raise ValueError(f"{s}/{n}: 특징 테이블의 epoch이 캐시와 맞지 않는다")
        out.append(Night(s, int(n), g[FEATURE_COLS].to_numpy(np.float32), lab))
        n_rows += len(g)
    if n_rows != len(df):
        raise ValueError(f"특징 테이블에 캐시에 없는 행이 있다({len(df) - n_rows}행)")
    return out


class FeatStandardizer:
    """값 열: 학습 밤의 중앙값으로 NaN을 채우고, 채운 학습 값의 평균·표준편차로 표준화. 표시 열은 그대로."""

    def __init__(self):
        self.median = self.mean = self.std = None

    def fit(self, nights):
        v = np.concatenate([nt.x[:, :N_VALUE] for nt in nights]).astype(np.float64)
        self.median = np.nanmedian(v, axis=0)
        filled = np.where(np.isnan(v), self.median, v)
        self.mean, self.std = filled.mean(0), filled.std(0)
        if not (np.isfinite(self.median).all() and np.isfinite(self.std).all() and (self.std > 0).all()):
            raise ValueError(f"표준화 통계 이상: median={self.median}, std={self.std}")
        return self

    def apply(self, x):
        v = x[:, :N_VALUE].astype(np.float64)
        v = np.where(np.isnan(v), self.median, v)
        out = x.copy()
        out[:, :N_VALUE] = ((v - self.mean) / self.std).astype(np.float32)
        return out

    def to_dict(self):
        return dict(value_cols=VALUE_COLS, flag_cols=FLAG_COLS, median=self.median.tolist(),
                    mean=self.mean.tolist(), std=self.std.tolist())


class ZeroStandardizer(FeatStandardizer):
    """대조군(-zero): 통계는 똑같이 구해 기록하되 모델에는 모든 열을 0으로 넣는다.

    신호가 전혀 없어도 밤 전체를 보는 모델은 밤 안의 위치(conv의 0 패딩이 드러내는 양끝)로 점수를 얻는다.
    그 크기를 재는 기준점이다(results/track_b/checks.md의 같은 점검을 5개 fold 평가로 한 것).
    """

    def apply(self, x):
        return np.zeros_like(x)


def std_class(model):
    return ZeroStandardizer if "zero" in model.split("-")[1:] else FeatStandardizer


class FeatModel(nn.Module):
    """SeqModel에서 epoch 인코더만 바꾼 것. x (B, T, F) → Linear → LayerNorm → 백본 → 선형 출력.

    출력 LayerNorm은 원래 인코더의 마지막 층과 같아서, 백본이 받는 입력의 크기 기준이 같다.
    """

    def __init__(self, backbone, f_in, k):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(f_in, D_ENC), nn.LayerNorm(D_ENC))
        self.backbone = BACKBONES[backbone]()
        self.head = nn.Linear(self.backbone.d_out, k)

    def forward(self, x, mask, lengths=None):
        return self.head(self.backbone(self.encoder(x), mask, lengths))


def build_model(cfg):
    return FeatModel(backbone_name(cfg.model), len(FEATURE_COLS), cfg.k)


def select_all(x, inp):
    """특징 입력은 열을 고르지 않는다(입력 이름은 both 하나뿐)."""
    return x


def make_config(model="tcn-featA", k=4, max_epochs=100):
    if "featA" not in model.split("-")[1:]:
        raise ValueError(f"연결 실험의 모델 이름에는 -featA가 들어가야 한다(증강을 끄는 표시): {model}")
    cfg = Config(model=model, inp="both", k=k, seed=parse_model_seed(model), max_epochs=max_epochs)
    if cfg.augment or cfg.ctx is not None:
        raise ValueError("연결 실험은 증강 없이 밤 전체 입력으로만 돌린다")
    return cfg


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cfg, table=TABLE, nights=None, log=print):
    nights = nights if nights is not None else load_feature_nights(table)
    device = default_device()
    parts, splits, per_fold = [], [], []
    t0 = time.time()
    for fold in sorted(io.load_folds().fold.unique()):
        pred, info, model = train_fold(int(fold), cfg, nights, device, log=lambda *_: None,
                                       make_std=std_class(cfg.model), build_model=build_model, select=select_all)
        ck = CKPT_DIR / cfg.name
        ck.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ck / f"fold{fold}.pt")
        parts.append(pred)
        splits.append(info["split"])
        per_fold.append({k: info[k] for k in SUMMARY_KEYS})
        log(f"fold {fold}: best epoch {info['best_epoch']}, val macro-F1 {info['val_macro_f1']:.4f}, "
            f"학습 {info['train_sec']:.0f}초")
    df = pd.concat(parts, ignore_index=True)
    path = save_preds(df, track="integration", model=cfg.model, inp=cfg.inp, k=cfg.k, config=dict(
        seed=cfg.seed, splits=splits, hparams=hparams(cfg), device=str(device),
        encoder=f"Linear({len(FEATURE_COLS)}→{D_ENC}) + LayerNorm",
        feature_table=dict(file=str(table), sha256=sha256(table), value_cols=VALUE_COLS, flag_cols=FLAG_COLS),
        compare_to="preds/track_b/tcn-noaug__both__4.parquet",
        control="특징을 모두 0으로 넣음" if std_class(cfg.model) is ZeroStandardizer else None,
        n_params=per_fold[0]["n_params"],
        train_sec_total=round(sum(f["train_sec"] for f in per_fold), 1),
        infer_sec_total=round(sum(f["infer_sec"] for f in per_fold), 2),
        wall_sec=round(time.time() - t0, 1), folds=per_fold,
        cache=str(io.cache_dir()), folds_file=str(io.folds_path()),
    ))
    log(f"{path} ({len(df)}행, {time.time() - t0:.0f}초)")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", nargs="+", default=["tcn-featA"],
                    help="백본-featA[-s{n}][-zero] (예: tcn-featA, tcn-featA-s1, tcn-featA-zero)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--evaluate", action="store_true", help="저장 뒤 평가(4-class면 Bidslab68/2 제외판도)")
    a = ap.parse_args()
    nights = load_feature_nights(Path(a.table))
    rc = 0
    for model in a.model:
        path = run(make_config(model, a.k, a.max_epochs), Path(a.table), nights)
        if a.evaluate:
            cmd = [sys.executable, "-m", "src.common.evaluate", str(path)]
            rc |= subprocess.run(cmd).returncode
            if a.k == 4:
                rc |= subprocess.run(cmd + ["--exclude-nights", "Bidslab68/2"]).returncode
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
