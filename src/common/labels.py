"""라벨 코드와 K-class 변환. 두 트랙과 평가 스크립트가 같이 쓴다.

캐시의 라벨은 다섯 단계 코드다: 0 Wake, 1 N1, 2 N2, 3 N3, 4 REM, -1 Unknown.
(원본의 Unknown=5는 캐시를 만들 때 -1로 바꾼다.)
"""
import numpy as np

UNKNOWN = -1
RAW_UNKNOWN = 5  # labels.mat 안의 Unknown 코드

# K → 다섯 단계 코드(0~4)를 K-class로 보내는 표
_MAPS = {
    2: np.array([0, 1, 1, 1, 1]),  # Wake, Sleep
    3: np.array([0, 1, 1, 1, 2]),  # Wake, NREM, REM
    4: np.array([0, 1, 1, 2, 3]),  # Wake, Light, Deep, REM
    5: np.array([0, 1, 2, 3, 4]),  # Wake, N1, N2, N3, REM
}

CLASS_NAMES = {
    2: ["Wake", "Sleep"],
    3: ["Wake", "NREM", "REM"],
    4: ["Wake", "Light", "Deep", "REM"],
    5: ["Wake", "N1", "N2", "N3", "REM"],
}


def from_raw(raw):
    """labels.mat의 코드(0~5) → 캐시 코드(0~4, Unknown -1). int8."""
    raw = np.asarray(raw).ravel().astype(np.int16)
    bad = (raw < 0) | (raw > RAW_UNKNOWN)
    if bad.any():
        raise ValueError(f"알 수 없는 라벨 코드: {np.unique(raw[bad])}")
    return np.where(raw == RAW_UNKNOWN, UNKNOWN, raw).astype(np.int8)


def to_k(label, k):
    """캐시 코드(0~4, -1) → K-class(0~K-1, -1). Unknown은 -1 그대로."""
    if k not in _MAPS:
        raise ValueError(f"K는 2, 3, 4, 5 중 하나: {k}")
    label = np.asarray(label).astype(np.int64)
    if ((label < UNKNOWN) | (label > 4)).any():
        raise ValueError("캐시 라벨은 -1~4여야 한다")
    out = np.full(label.shape, UNKNOWN, dtype=np.int64)
    ok = label != UNKNOWN
    out[ok] = _MAPS[k][label[ok]]
    return out
