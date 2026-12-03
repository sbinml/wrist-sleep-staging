"""fold 하나 학습과 예측 (docs/partb/plan.md 4절).

    uv run --group seq python -m src.seq.train --fold 0 --model tcn --input both --k 4
    → preds/seq/_folds/tcn__both__4/fold0.parquet + fold0.json, checkpoints/seq/tcn__both__4/fold0.pt

5개 fold를 합쳐 save_preds로 저장하는 것은 run.py가 한다.
"""
import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import src.seq  # noqa: F401  (CUBLAS_WORKSPACE_CONFIG)
from src.common.labels import UNKNOWN
from src.common.preds import prob_cols
from src.common.split import get_split
from src.seq import data as D
from src.seq.models import SeqModel, backbone_name, n_params

VAL_FRAC = 0.15
SPLIT_SEED = 0
FOLD_DIR = Path("preds/seq/_folds")
CKPT_DIR = Path("checkpoints/seq")


@dataclass
class Config:
    model: str = "tcn"  # 백본 이름 + 변형(-s1, -noaug, -wce …)
    inp: str = "both"
    k: int = 4
    seed: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 5
    max_epochs: int = 100
    patience: int = 15
    batch_nights: int = 16
    clip: float = 1.0
    class_weight: bool = False  # E6만 True
    augment: bool = None  # None이면 use_augment(model, inp)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.augment is None:
            self.augment = D.use_augment(self.model, self.inp)

    @property
    def name(self):
        return f"{self.model}__{self.inp}__{self.k}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    # TF32는 conv·행렬곱 정밀도를 약 1e-3으로 낮춰 패딩 불변 검사를 흐린다. 모델이 작아 꺼도 느리지 않다
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensors(nights, std, cfg, device):
    """표준화와 입력 선택을 마친 (x, y) 텐서 목록. 증강은 배치 때 표준화된 8채널에 건다."""
    out = []
    for nt in nights:
        xs = std.apply(nt.x)
        out.append((torch.from_numpy(xs).to(device), torch.from_numpy(D.labels_k(nt, cfg.k)).to(device)))
    return out


def masked_ce(logits, y, weight=None):
    """Unknown(-1)과 패딩(-1) 위치를 뺀 평균 교차 엔트로피. logits (B, T, K), y (B, T)."""
    K = logits.shape[-1]
    return F.cross_entropy(logits.reshape(-1, K), y.reshape(-1), weight=weight, ignore_index=UNKNOWN)


def class_weights(nights, k):
    """w_c = N / (K · N_c). N_c는 학습 밤의 알려진 라벨 수."""
    y = np.concatenate([D.labels_k(nt, k) for nt in nights])
    y = y[y != UNKNOWN]
    n_c = np.bincount(y, minlength=k).astype(np.float64)
    return len(y) / (k * n_c)


def _batches(n, size, rng):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    return [order[i:i + size] for i in range(0, n, size)]


@torch.no_grad()
def predict_probs(model, items, cfg, device, batch=16):
    """밤마다 (n_epoch, K) 확률. 패딩은 잘라 낸다."""
    model.eval()
    out = []
    for idx in _batches(len(items), batch, None):
        xs = [D.select_input(items[i][0], cfg.inp) for i in idx]
        ys = [items[i][1] for i in idx]
        X, _, mask, lengths = D.pad_batch(xs, ys)
        P = torch.softmax(model(X, mask, lengths).float(), -1).cpu().numpy()
        out += [P[j, :int(lengths[j])] for j in range(len(idx))]
    return out


def macro_f1(items, probs, k):
    """알려진 epoch을 모두 모아 한 번에 계산(evaluate.py와 같은 식)."""
    y = np.concatenate([it[1].cpu().numpy() for it in items])
    yhat = np.concatenate([p.argmax(1) for p in probs])
    ok = y != UNKNOWN
    return float(f1_score(y[ok], yhat[ok], labels=list(range(k)), average="macro", zero_division=0))


def lr_lambda(warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return f


def fit(train_nights, val_nights, std, cfg, device=None, log=print):
    """학습 밤으로 학습, 검증 밤으로 조기 종료. 최고 시점의 가중치를 담은 모델과 기록을 돌려준다."""
    device = device or default_device()
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    tr = to_tensors(train_nights, std, cfg, device)
    va = to_tensors(val_nights, std, cfg, device)
    c_in = len(D.INPUT_CHANNELS[cfg.inp])
    model = SeqModel(backbone_name(cfg.model), c_in, cfg.k).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    spe = math.ceil(len(tr) / cfg.batch_nights)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.warmup_epochs * spe, cfg.max_epochs * spe))
    weight = torch.tensor(class_weights(train_nights, cfg.k), dtype=torch.float32, device=device) if cfg.class_weight else None

    seen = set()
    hist, best = [], dict(f1=-1.0, epoch=-1, state=None)
    n_aug = 0
    t0 = time.time()
    for ep in range(cfg.max_epochs):
        model.train()
        losses = []
        for idx in _batches(len(tr), cfg.batch_nights, rng):
            xs, ys = [], []
            for i in idx:
                x, y = tr[i]
                if cfg.augment:
                    x_np, info = D.bundle_dropout(x.cpu().numpy(), rng)
                    if info is not None:
                        x = torch.from_numpy(x_np).to(device)
                        n_aug += 1
                xs.append(D.select_input(x, cfg.inp))
                ys.append(y)
                seen.add(train_nights[i].subject)
            X, Y, mask, lengths = D.pad_batch(xs, ys)
            loss = masked_ce(model(X, mask, lengths), Y, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            sched.step()
            losses.append(loss.item())
        f1 = macro_f1(va, predict_probs(model, va, cfg, device), cfg.k)
        hist.append(dict(epoch=ep, train_loss=float(np.mean(losses)), val_macro_f1=f1, sec=round(time.time() - t0, 1)))
        log(f"epoch {ep:3d}  loss {np.mean(losses):.4f}  val F1 {f1:.4f}  {time.time() - t0:.0f}s")
        if f1 > best["f1"]:
            best = dict(f1=f1, epoch=ep, state=copy.deepcopy(model.state_dict()))
        elif ep - best["epoch"] >= cfg.patience:
            break
    train_sec = time.time() - t0
    model.load_state_dict(best["state"])
    info = dict(best_epoch=best["epoch"], val_macro_f1=best["f1"], epochs_run=len(hist), train_sec=round(train_sec, 1),
                steps_per_epoch=spe, n_params=n_params(model), train_subjects_seen=sorted(seen),
                n_aug_nights=n_aug, history=hist)
    return model, info


def train_fold(fold, cfg, nights=None, device=None, log=print):
    """fold 하나: 분할 → 표준화(sp.train) → 학습 → 평가 피험자 모든 epoch 예측.

    돌려주는 것: 예측 DataFrame(subject, night, epoch, fold, y_true, p_*), 기록 dict.
    """
    device = device or default_device()
    sp = get_split(fold, val_frac=VAL_FRAC, seed=SPLIT_SEED)
    nights = nights if nights is not None else D.load_nights()
    by = {s: [nt for nt in nights if nt.subject in set(getattr(sp, s))] for s in ("train", "val", "test")}
    std = D.Standardizer().fit(by["train"])
    model, info = fit(by["train"], by["val"], std, cfg, device, log)
    if info["train_subjects_seen"] != sorted(sp.train):
        raise AssertionError("학습에 쓴 피험자가 sp.train과 다르다")

    t0 = time.time()
    te = to_tensors(by["test"], std, cfg, device)
    probs = predict_probs(model, te, cfg, device)
    infer_sec = time.time() - t0
    parts = []
    for nt, (_, y), p in zip(by["test"], te, probs):
        df = pd.DataFrame(p, columns=prob_cols(cfg.k))
        df.insert(0, "y_true", y.cpu().numpy())
        df.insert(0, "fold", fold)
        df.insert(0, "epoch", np.arange(1, nt.n_epoch + 1))
        df.insert(0, "night", nt.night)
        df.insert(0, "subject", nt.subject)
        parts.append(df)
    info.update(fold=fold, split=sp.to_dict(), standardizer=std.to_dict(), infer_sec=round(infer_sec, 2),
                n_test_rows=int(sum(nt.n_epoch for nt in by["test"])), device=str(device))
    return pd.concat(parts, ignore_index=True), info, model


def hparams(cfg):
    from src.seq import models as M
    return dict(**asdict(cfg), val_frac=VAL_FRAC, split_seed=SPLIT_SEED, enc_hidden=M.ENC_HIDDEN,
                dropout=M.DROPOUT, aug_p=D.AUG_P, aug_span=D.AUG_SPAN, torch=torch.__version__)


def save_fold(pred, info, model, cfg, fold):
    out = FOLD_DIR / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    ck = CKPT_DIR / cfg.name
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck / f"fold{fold}.pt")
    info = dict(info, weight_bytes=(ck / f"fold{fold}.pt").stat().st_size, config=hparams(cfg))
    pred.to_parquet(out / f"fold{fold}.parquet", index=False)
    (out / f"fold{fold}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    return out / f"fold{fold}.parquet", info


def parse_model_seed(model):
    """'tcn-s1' → 1. 표시가 없으면 0."""
    for t in model.split("-")[1:]:
        if t.startswith("s") and t[1:].isdigit():
            return int(t[1:])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--model", default="tcn")
    ap.add_argument("--input", default="both", choices=list(D.INPUT_CHANNELS))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-epochs", type=int, default=100)
    a = ap.parse_args()
    cfg = Config(model=a.model, inp=a.input, k=a.k, seed=parse_model_seed(a.model), max_epochs=a.max_epochs,
                 class_weight="wce" in a.model.split("-")[1:])
    pred, info, model = train_fold(a.fold, cfg)
    path, info = save_fold(pred, info, model, cfg, a.fold)
    print(f"{path}: best epoch {info['best_epoch']}, val macro-F1 {info['val_macro_f1']:.4f}, "
          f"학습 {info['train_sec']:.0f}초, 추론 {info['infer_sec']:.1f}초, 파라미터 {info['n_params']:,}")


if __name__ == "__main__":
    main()
