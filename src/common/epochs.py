"""시각 → epoch 변환. 두 트랙 모두 이 함수만 쓴다.

캐시의 시각은 모두 rec_start 기준 초다. PhysioNet 정의에 따라
epoch k(1부터)는 [30(k-1), 30k) 초 구간이다.
"""
import numpy as np

EPOCH_SEC = 30.0


def to_epoch(t_rel):
    """rec_start 기준 초 → epoch 번호(1부터). 0초 → 1, 30초 → 2."""
    return (np.floor(np.asarray(t_rel, dtype=np.float64) / EPOCH_SEC) + 1).astype(np.int64)


def in_range(t_rel, n_epoch):
    """[0, 30·n_epoch) 안쪽이면 True. 30·n_epoch초는 구간 밖이다."""
    t = np.asarray(t_rel, dtype=np.float64)
    return (t >= 0) & (t < EPOCH_SEC * n_epoch)


def epoch_index(t_rel, n_epoch):
    """0부터 세는 배열 인덱스(to_epoch − 1). 구간 밖이면 -1."""
    idx = to_epoch(t_rel) - 1
    return np.where(in_range(t_rel, n_epoch), idx, -1)
