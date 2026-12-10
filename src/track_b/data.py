"""밤 단위 텐서, 표준화, 증강, 배치 (docs/track_b/plan.md 2.3·2.4절, 4절).

흐름: load_nights() → Standardizer.fit(학습 피험자 밤) → apply → (학습 때만) bundle_dropout → pad_batch
"""
from dataclasses import dataclass

import numpy as np

from src.common import io
from src.common.labels import UNKNOWN, to_k
from src.track_b.build_seq_cache import CH, INPUT_CHANNELS, dang_mask, load_seq_night

STD_CH = [CH["ax"], CH["ay"], CH["az"], CH["act"], CH["dang"]]  # fold마다 표준화하는 채널
HR_BUNDLE = [CH["hr_z"], CH["hr_obs"]]
ACC_BUNDLE = [CH["ax"], CH["ay"], CH["az"], CH["act"], CH["dang"], CH["acc_obs"]]
AUG_P = 0.5
AUG_SPAN = (10, 240)  # epoch, 양끝 포함


@dataclass
class Night:
    subject: str
    night: int
    x: np.ndarray  # (n_epoch, 6, 8) float32
    label: np.ndarray  # (n_epoch,) 캐시 라벨 코드(0~4, -1)

    @property
    def n_epoch(self):
        return len(self.label)


def load_nights(subjects=None, root=None):
    """시퀀스 캐시 + 공통 캐시의 전문가 라벨. subjects가 주어지면 그 피험자만."""
    keep = None if subjects is None else set(subjects)
    out = []
    for s, n in io.list_nights():
        if keep is not None and s not in keep:
            continue
        x = load_seq_night(s, n, root)
        with np.load(io.cache_dir() / s / f"{int(n)}.npz") as z:
            lab = z["label_expert"]
        if len(lab) != x.shape[0]:
            raise ValueError(f"{s}/{n}: 시퀀스 캐시 {x.shape[0]} epoch, 라벨 {len(lab)}")
        out.append(Night(s, int(n), x, lab))
    return out


def std_obs_mask(x):
    """(n_epoch, 6, 5) bool. STD_CH 각 채널이 관측된 칸. ax~act는 acc_obs, dang은 dang_mask."""
    ao = x[..., CH["acc_obs"]] > 0
    m = np.repeat(ao[..., None], len(STD_CH), axis=-1)
    m[..., -1] = dang_mask(ao)
    return m


class Standardizer:
    """ax~dang의 평균·표준편차를 학습 밤의 관측 칸으로만 구한다. 결측 칸은 표준화 뒤 0."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, nights):
        s1 = np.zeros(len(STD_CH))
        s2 = np.zeros(len(STD_CH))
        cnt = np.zeros(len(STD_CH))
        for nt in nights:
            v = nt.x[..., STD_CH].astype(np.float64)
            m = std_obs_mask(nt.x)
            s1 += (v * m).sum((0, 1))
            cnt += m.sum((0, 1))
        self.mean = s1 / cnt
        for nt in nights:
            v = nt.x[..., STD_CH].astype(np.float64)
            m = std_obs_mask(nt.x)
            s2 += (((v - self.mean) ** 2) * m).sum((0, 1))
        self.std = np.sqrt(s2 / cnt)
        if not (np.isfinite(self.std).all() and (self.std > 0).all()):
            raise ValueError(f"표준화 통계 이상: std={self.std}")
        return self

    def apply(self, x):
        out = x.copy()
        m = std_obs_mask(x)
        z = ((x[..., STD_CH] - self.mean) / self.std).astype(np.float32)
        out[..., STD_CH] = np.where(m, z, 0.0)
        return out

    def to_dict(self):
        return dict(channels=[k for k, v in CH.items() if v in STD_CH], mean=self.mean.tolist(), std=self.std.tolist())


def use_augment(model, inp):
    """묶음 결측 증강은 입력이 both이고 -noaug, -featA 변형이 아닐 때만 켠다."""
    tokens = set(model.split("-")[1:])
    return inp == "both" and not ({"noaug", "featA"} & tokens)


def bundle_dropout(x, rng, p=AUG_P, span=AUG_SPAN):
    """표준화된 (n_epoch, 6, 8) 한 밤에 묶음 결측을 넣은 사본. 지운 정보도 돌려준다.

    밤마다 확률 p로, hr 또는 acc 묶음 하나(각 0.5)의 연속 구간(span epoch, 균등)의
    값 채널과 obs 채널을 0으로. 두 묶음을 같이 지우지 않는다.
    """
    if rng.random() >= p:
        return x, None
    bundle = "hr" if rng.random() < 0.5 else "acc"
    n = x.shape[0]
    length = min(int(rng.integers(span[0], span[1] + 1)), n)
    start = int(rng.integers(0, n - length + 1))
    out = x.copy()
    out[start:start + length, :, HR_BUNDLE if bundle == "hr" else ACC_BUNDLE] = 0.0
    return out, (bundle, start, length)


def select_input(x, inp):
    return x[..., INPUT_CHANNELS[inp]]


def labels_k(nt, k):
    return to_k(nt.label, k)


def pad_batch(xs, ys):
    """밤 여러 개 → X (B, T, 6, C), Y (B, T) (패딩·Unknown = -1), mask (B, T) (실제 epoch = True).

    xs, ys: torch 텐서 목록. T = 배치에서 가장 긴 밤.
    """
    import torch
    from torch.nn.utils.rnn import pad_sequence

    lengths = torch.tensor([len(y) for y in ys], device=ys[0].device)
    X = pad_sequence(xs, batch_first=True, padding_value=0.0)
    Y = pad_sequence(ys, batch_first=True, padding_value=UNKNOWN)
    mask = torch.arange(X.shape[1], device=X.device)[None, :] < lengths[:, None]
    return X, Y, mask, lengths


def window_index(lengths, b, t, k):
    """E4 창(docs/track_b/plan.md 5.1절). 밤 b의 epoch t(0부터)를 가운데로 한 ±k 창.

    유효 구간 [max(0, t−k), min(n, t+k+1))만 잘라 앞으로 당기고 오른쪽에만 패딩한다.
    돌려주는 것: idx (N, 2k+1) 밤 안 위치(패딩 자리는 0), mask (N, 2k+1), center (N,) 창 안 가운데 위치.
    """
    import torch

    W = 2 * k + 1
    start = torch.clamp(t - k, min=0)
    end = torch.minimum(lengths[b], t + k + 1)
    ar = torch.arange(W, device=t.device)
    mask = ar[None, :] < (end - start)[:, None]
    idx = torch.where(mask, start[:, None] + ar[None, :], torch.zeros_like(ar)[None, :])
    return idx, mask, t - start
