"""학습·검증·평가 피험자 분할. 두 트랙 모두 이 함수로만 나눈다.

    from src.common.split import get_split
    sp = get_split(fold=0)            # sp.train, sp.val, sp.test : 피험자 이름 목록
    sp.to_dict()                      # 설정 JSON에 그대로 저장

- 평가 = folds.csv에서 해당 fold인 피험자
- 검증 = 나머지(학습 fold) 안에서 seed로 피험자 단위로 떼어 낸 것. 조기 종료·하이퍼파라미터용
- 세 집합이 겹치지 않는지, 합이 전체 피험자인지 확인한다
"""
from dataclasses import asdict, dataclass

import numpy as np

from src.common import io


@dataclass(frozen=True)
class Split:
    fold: int
    train: list
    val: list
    test: list

    def to_dict(self):
        return asdict(self)


def check_disjoint(train, val, test, all_subjects=None):
    tr, va, te = set(train), set(val), set(test)
    if tr & te or va & te or tr & va:
        raise AssertionError(f"피험자 겹침: train∩test={tr & te}, val∩test={va & te}, train∩val={tr & va}")
    if all_subjects is not None and (tr | va | te) != set(all_subjects):
        raise AssertionError("분할의 합이 전체 피험자와 다르다")


def get_split(fold, val_frac=0.0, seed=0):
    folds = io.load_folds()
    if fold not in set(folds.fold):
        raise ValueError(f"없는 fold: {fold}")
    test = sorted(folds.loc[folds.fold == fold, "subject"])
    rest = sorted(folds.loc[folds.fold != fold, "subject"])
    n_val = int(round(len(rest) * val_frac))
    rng = np.random.default_rng(seed * 100 + fold)
    val = sorted(str(s) for s in rng.choice(rest, size=n_val, replace=False)) if n_val else []
    train = sorted(set(rest) - set(val))
    check_disjoint(train, val, test, folds.subject)
    return Split(int(fold), [str(s) for s in train], list(val), [str(s) for s in test])
