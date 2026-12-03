"""epoch 인코더 + 시퀀스 백본 + 선형 출력 (docs/partb/plan.md 3절).

    x (B, T, 6, C) → EpochEncoder → (B, T, 64) → 백본 → (B, T, D) → Linear → (B, T, K)

패딩(mask = False) 위치는 백본 계산에서 뺀다. 정규화는 시점별 LayerNorm만 쓴다.
계획에 값이 없는 세부 설정(인코더 은닉 32, dropout 0.1, GELU, pre-norm 잔차)은 여기서 고정한다.
"""
import torch
from torch import nn
import torch.nn.functional as F

D_ENC = 64
ENC_HIDDEN = 32
DROPOUT = 0.1


class EpochEncoder(nn.Module):
    """epoch 하나의 칸 6개 → 64차원. conv 2층(kernel 3) 뒤 칸 축 평균·최대 풀링. epoch끼리 섞지 않는다."""

    def __init__(self, c_in, d=D_ENC, hidden=ENC_HIDDEN):
        super().__init__()
        assert 2 * hidden == d
        self.conv1 = nn.Conv1d(c_in, hidden, 3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        B, T, S, C = x.shape
        h = x.reshape(B * T, S, C).transpose(1, 2)  # (B·T, C, 6)
        h = F.gelu(self.conv1(h))
        h = F.gelu(self.conv2(h))
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)
        return self.norm(h).reshape(B, T, -1)


class TCNBlock(nn.Module):
    """pre-norm 잔차 블록: [LN → GELU → 패딩 0 → conv(kernel 5, dilation d)] × 2. 비인과(양쪽 대칭)."""

    def __init__(self, d, dilation, kernel=5, dropout=DROPOUT):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.conv1 = nn.Conv1d(d, d, kernel, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(d, d, kernel, dilation=dilation, padding=pad)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _conv(conv, h, m):
        # 모든 conv 앞에서 패딩 위치를 0으로 다시 덮는다(3절)
        return conv((h * m).transpose(1, 2)).transpose(1, 2)

    def forward(self, h, m):
        z = self._conv(self.conv1, F.gelu(self.ln1(h)), m)
        z = self._conv(self.conv2, self.drop(F.gelu(self.ln2(z))), m)
        return h + z


class TCN(nn.Module):
    """팽창 잔차 블록 9개(dilation 1…256). 한 출력이 보는 범위 ±2,044 epoch."""

    def __init__(self, d_in=D_ENC, d=64, n_blocks=9, kernel=5, dropout=DROPOUT):
        super().__init__()
        self.proj = nn.Identity() if d_in == d else nn.Linear(d_in, d)
        self.blocks = nn.ModuleList(TCNBlock(d, 2 ** i, kernel, dropout) for i in range(n_blocks))
        self.norm = nn.LayerNorm(d)
        self.d_out = d
        self.receptive = sum(2 * (kernel - 1) // 2 * 2 ** i for i in range(n_blocks))

    def forward(self, h, mask, lengths=None):
        m = mask.unsqueeze(-1).to(h.dtype)
        h = self.proj(h)
        for b in self.blocks:
            h = b(h, m)
        return self.norm(h)


BACKBONES = {"tcn": TCN}


class SeqModel(nn.Module):
    def __init__(self, backbone, c_in, k):
        super().__init__()
        self.encoder = EpochEncoder(c_in)
        self.backbone = BACKBONES[backbone]()
        self.head = nn.Linear(self.backbone.d_out, k)

    def forward(self, x, mask, lengths=None):
        """x (B, T, 6, C), mask (B, T) → 로짓 (B, T, K). 패딩 위치의 출력은 쓰지 않는다."""
        return self.head(self.backbone(self.encoder(x), mask, lengths))

    def window_logits(self, E, lengths, b, t, k):
        """E4: 인코더 출력 E (B, T, 64)에서 ±k 창을 잘라 백본에 넣고 가운데 epoch의 로짓 (N, K).

        인코더는 밤마다 한 번(E를 만들 때)만 돈다. 창의 패딩 위치는 백본 계산에서 빠진다.
        """
        from src.seq.data import window_index
        idx, wmask, center = window_index(lengths, b, t, k)
        H = self.backbone(E[b[:, None], idx], wmask, wmask.sum(1))
        return self.head(H[torch.arange(len(b), device=H.device), center])


def backbone_name(model):
    """'tcn-noaug' → 'tcn'"""
    return model.split("-")[0]


def n_params(model):
    return sum(p.numel() for p in model.parameters())
