"""epoch 인코더 + 시퀀스 백본 + 선형 출력 (docs/track_b/plan.md 3절).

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


class BiLSTM(nn.Module):
    """2층 양방향 LSTM, 방향당 64. D = 128.

    pack_padded_sequence(enforce_sorted=False)로 밤마다 실제 길이만 돌린다.
    역방향이 패딩에서 출발하지 않는다. 층 사이 dropout은 nn.LSTM의 것.
    """

    def __init__(self, d_in=D_ENC, hidden=64, n_layers=2, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, n_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(2 * hidden)
        self.d_out = 2 * hidden

    def forward(self, h, mask, lengths=None):
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        if lengths is None:
            lengths = mask.sum(1)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        return self.norm(out)


def rope(x, base=10000.0):
    """상대 위치 인코딩(RoPE). x (B, H, T, d_head), 위치는 0…T−1.

    두 epoch 사이의 내적이 위치 차이에만 의존하므로, 창의 시작 위치나 오른쪽 패딩 길이가 달라도
    같은 상대 배치면 같은 결과가 된다.
    """
    T, d = x.shape[-2], x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float64) / d)
    ang = torch.arange(T, device=x.device, dtype=torch.float64)[:, None] * inv[None, :]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    """pre-norm: x + Attn(LN(x)), x + FFN(LN(x)). 패딩 위치는 key에서 뺀다(key_padding_mask)."""

    def __init__(self, d, n_heads, ff=4, dropout=DROPOUT):
        super().__init__()
        self.h = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff * d, d))
        self.drop = nn.Dropout(dropout)
        self.p_attn = dropout

    def forward(self, x, key_ok):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        # key_ok (B, T): True인 key만 본다. (B, 1, 1, T)로 넓혀 모든 query·head에 같은 마스크
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_ok[:, None, None, :],
                                           dropout_p=self.p_attn if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.ln2(x)))


class Transformer(nn.Module):
    """4층, 64차원, 헤드 4개, RoPE. D = 64. 밤 전체를 본다."""

    def __init__(self, d_in=D_ENC, d=64, n_layers=4, n_heads=4, dropout=DROPOUT):
        super().__init__()
        self.proj = nn.Identity() if d_in == d else nn.Linear(d_in, d)
        self.blocks = nn.ModuleList(TransformerBlock(d, n_heads, dropout=dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.d_out = d

    def forward(self, h, mask, lengths=None):
        h = self.proj(h)
        for b in self.blocks:
            h = b(h, mask)
        return self.norm(h)


BACKBONES = {"tcn": TCN, "bilstm": BiLSTM, "transformer": Transformer}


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
        from src.track_b.data import window_index
        idx, wmask, center = window_index(lengths, b, t, k)
        H = self.backbone(E[b[:, None], idx], wmask, wmask.sum(1))
        return self.head(H[torch.arange(len(b), device=H.device), center])


def backbone_name(model):
    """'tcn-noaug' → 'tcn'"""
    return model.split("-")[0]


def n_params(model):
    return sum(p.numel() for p in model.parameters())
