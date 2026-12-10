"""E4 문맥 창 검사 (docs/track_b/plan.md 5.1절, 10절 "문맥 창")."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.track_b import data as D  # noqa: E402
from src.track_b.models import SeqModel  # noqa: E402
from src.track_b.train import Config, fit, predict_probs, set_seed, to_tensors  # noqa: E402

BACKBONES = ["tcn", "bilstm", "transformer"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model(backbone, seed=0):
    torch.manual_seed(seed)
    return SeqModel(backbone, 8, 4).double().eval()


def _centers(model, x, t, k):
    """밤 하나 x (n, 6, 8)에서 가운데 t들의 로짓. 인코더는 밤 전체에 한 번."""
    n = x.shape[0]
    E = model.encoder(x[None])
    t = torch.as_tensor(t)
    return model.window_logits(E, torch.tensor([n]), torch.zeros_like(t), t, k)


def _alone(model, x):
    """잘라 낸 구간을 패딩 없이 밤 전체 방식으로 넣은 로짓 (n, K)."""
    n = x.shape[0]
    return model(x[None], torch.ones(1, n, dtype=torch.bool), torch.tensor([n]))[0]


def test_window_index_right_padding():
    lengths = torch.tensor([10, 4])
    b = torch.tensor([0, 0, 0, 1])
    t = torch.tensor([0, 5, 9, 2])
    idx, mask, c = D.window_index(lengths, b, t, k=2)
    assert idx.tolist() == [[0, 1, 2, 0, 0], [3, 4, 5, 6, 7], [7, 8, 9, 0, 0], [0, 1, 2, 3, 0]]
    assert mask.sum(1).tolist() == [3, 5, 3, 4]
    assert c.tolist() == [0, 2, 2, 2]
    # 유효 구간은 언제나 0번에서 시작한다(왼쪽 패딩 없음)
    assert mask[:, 0].all()


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("k", [0, 2, 5])
def test_outside_window_does_not_matter(backbone, k):
    m = _model(backbone)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(60, 6, 8, dtype=torch.float64, generator=g)
    t = 30
    base = _centers(m, x, [t], k)
    x2 = x.clone()
    x2[:t - k] = torch.randn(t - k, 6, 8, dtype=torch.float64, generator=g) * 10
    x2[t + k + 1:] = torch.randn(60 - t - k - 1, 6, 8, dtype=torch.float64, generator=g) * 10
    assert torch.allclose(base, _centers(m, x2, [t], k), atol=1e-12, rtol=0)
    # 창 안쪽을 바꾸면 달라진다(검사가 헛돌지 않는지)
    x3 = x.clone()
    x3[t + k] += 5
    assert not torch.allclose(base, _centers(m, x3, [t], k))


@pytest.mark.parametrize("backbone", BACKBONES)
def test_encoder_once_equals_per_window(backbone):
    m = _model(backbone)
    x = torch.randn(40, 6, 8, dtype=torch.float64)
    k = 4
    once = _centers(m, x, list(range(40)), k)
    per = torch.stack([_alone(m, x[max(0, t - k):min(40, t + k + 1)])[t - max(0, t - k)] for t in range(40)])
    assert torch.allclose(once, per, atol=1e-12, rtol=0)


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("k", [3, 80])
def test_first_and_last_epoch_match_cropped(backbone, k):
    m = _model(backbone)
    n = 50
    x = torch.randn(n, 6, 8, dtype=torch.float64)
    got = _centers(m, x, [0, n - 1], k)
    first = _alone(m, x[:min(n, k + 1)])[0]
    last_crop = x[max(0, n - 1 - k):]
    last = _alone(m, last_crop)[len(last_crop) - 1]
    assert torch.allclose(got[0], first, atol=1e-12, rtol=0)
    assert torch.allclose(got[1], last, atol=1e-12, rtol=0)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_batched_nights_and_chunking(backbone):
    """여러 밤을 한 배치로, 창을 몇 개씩 나눠 넣어도 밤마다 따로 한 결과와 같다."""
    rng = np.random.default_rng(0)
    nights = [D.Night("A", i, rng.normal(size=(n, 6, 8)).astype(np.float32), np.zeros(n, np.int8))
              for i, n in enumerate((30, 75, 12))]
    for nt in nights:
        nt.x[..., D.STD_CH] = np.where(D.std_obs_mask(nt.x), nt.x[..., D.STD_CH], 0)
    std = D.Standardizer().fit(nights)
    set_seed(0)  # 학습·예측과 같은 설정(TF32 끔)
    m = SeqModel(backbone, 8, 4).to(DEV)
    items = to_tensors(nights, std, Config(), DEV)
    a = predict_probs(m, items, Config(model=f"{backbone}-ctx5", predict_chunk=7), DEV)
    b = [predict_probs(m, [it], Config(model=f"{backbone}-ctx5", predict_chunk=4096), DEV)[0] for it in items]
    assert [len(p) for p in a] == [30, 75, 12]
    for p, q in zip(a, b):
        assert np.abs(p - q).max() < 1e-5


def test_ctx_parsed_from_name():
    assert Config(model="tcn-ctx80").ctx == 80
    assert Config(model="tcn-ctx0").ctx == 0
    assert Config(model="tcn").ctx is None


@pytest.mark.parametrize("backbone", BACKBONES)
def test_ctx_training_runs_and_reproduces(backbone):
    rng = np.random.default_rng(0)
    nights = []
    for i, n in enumerate((120, 90, 150, 60)):
        x = rng.normal(size=(n, 6, 8)).astype(np.float32)
        x[..., D.STD_CH] = np.where(D.std_obs_mask(x), x[..., D.STD_CH], 0)
        lab = ((np.arange(n) // 10) % 5).astype(np.int8)
        lab[:5] = -1
        nights.append(D.Night("A", i, x, lab))
    std = D.Standardizer().fit(nights[:3])
    cfg = Config(model=f"{backbone}-ctx3", max_epochs=2, ctx_steps=3, ctx_nights=2, ctx_centers=8)
    runs = []
    for _ in range(2):
        m, info = fit(nights[:3], nights[3:], std, cfg, DEV, log=lambda *_: None)
        assert info["steps_per_epoch"] == 3
        runs.append(np.concatenate(predict_probs(m, to_tensors(nights[3:], std, cfg, DEV), cfg, DEV)))
    assert runs[0].shape == (60, 4)
    assert np.array_equal(runs[0], runs[1])
