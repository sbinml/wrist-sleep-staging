import numpy as np
import pytest

from src.common.epochs import epoch_index, in_range, to_epoch
from src.common.labels import UNKNOWN, from_raw, to_k


def test_epoch_boundaries():
    # PhysioNet 정의: epoch k = floor(t/30) + 1
    assert to_epoch(0.0) == 1
    assert to_epoch(29.999) == 1
    assert to_epoch(30.0) == 2
    assert to_epoch(59.999) == 2


def test_epoch_range():
    n = 10
    assert in_range(0.0, n)
    assert in_range(30 * n - 0.001, n)
    assert not in_range(30.0 * n, n)  # 30·n_epoch초는 구간 밖
    assert not in_range(-0.001, n)
    assert list(epoch_index([0.0, 30.0, 299.9, 300.0, -1.0], n)) == [0, 1, 9, -1, -1]


def test_from_raw():
    assert list(from_raw([0, 1, 2, 3, 4, 5])) == [0, 1, 2, 3, 4, UNKNOWN]
    with pytest.raises(ValueError):
        from_raw([6])


@pytest.mark.parametrize("k,expected", [
    (2, [0, 1, 1, 1, 1, -1]),
    (3, [0, 1, 1, 1, 2, -1]),
    (4, [0, 1, 1, 2, 3, -1]),
    (5, [0, 1, 2, 3, 4, -1]),
])
def test_to_k(k, expected):
    assert list(to_k(np.array([0, 1, 2, 3, 4, -1]), k)) == expected


def test_to_k_rejects_raw_unknown():
    with pytest.raises(ValueError):
        to_k([5], 4)  # 원본 코드 5를 변환 없이 넣으면 거부
