"""fold 0 누수 대조 실험 (P4 진단, 평가 점수는 쓰지 않는다).

    uv run --group track_b python -m src.track_b.sanity_controls

입력을 모두 0으로 한 학습과 학습 밤의 라벨을 다른 밤 것으로 바꾼 학습의 검증 macro-F1,
같은 분할에서 로지스틱 기준선의 검증 macro-F1. 결과는 results/track_b/checks.md에 손으로 옮긴다.
"""
import numpy as np

import src.track_b  # noqa: F401
from sklearn.metrics import f1_score
from src.common.split import get_split
from src.common import baseline as B
from src.common.labels import to_k, UNKNOWN
from src.track_b import data as D
from src.track_b.train import Config, fit
sp = get_split(0, val_frac=0.15, seed=0)
nights = D.load_nights()
tr = [n for n in nights if n.subject in sp.train]; va = [n for n in nights if n.subject in sp.val]
q = lambda *_: None
std = D.Standardizer().fit(tr)
# 1) 입력 전부 0 (학습·검증 모두)
z = lambda ns: [D.Night(n.subject, n.night, np.zeros_like(n.x), n.label) for n in ns]
_, i1 = fit(z(tr), z(va), std, Config(model="tcn-noaug"), log=q)
print("입력 0:", round(i1["val_macro_f1"], 4), "best", i1["best_epoch"])
# 2) 학습 밤의 라벨을 다른 밤 라벨로 (길이는 반복·자르기로 맞춤)
rng = np.random.default_rng(0); perm = rng.permutation(len(tr))
def relabel(n, src):
    lab = np.resize(src.label, n.n_epoch)
    return D.Night(n.subject, n.night, n.x, lab)
tr2 = [relabel(n, tr[j]) for n, j in zip(tr, perm)]
_, i2 = fit(tr2, va, std, Config(model="tcn-noaug"), log=q)
print("라벨 섞음:", round(i2["val_macro_f1"], 4), "best", i2["best_epoch"])
# 3) 같은 분할에서 로지스틱 기준선(검증 피험자)
t = B.build_feature_table(8); t["y"] = to_k(t.label_expert.to_numpy(), 4)
a = t[t.subject.isin(sp.train) & (t.y != UNKNOWN)]; b = t[t.subject.isin(sp.val) & (t.y != UNKNOWN)]
m = B.make_model().fit(a[B.FEATS["both"]].to_numpy(), a.y)
print("기준선 val:", round(f1_score(b.y, m.predict(b[B.FEATS["both"]].to_numpy()), average="macro"), 4))
