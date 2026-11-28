# wrist-sleep-staging

손목 심박·가속도(BID Sleep, PhysioNet v1.0.1) 기반 4단계 수면 분류. 계획은 `docs/`를 본다.

## 환경

```
uv sync
uv run pytest
```

## 원본 받기

```
bash src/common/download.sh 6     # ZIP 6.35 GB를 6구간으로 나눠 받음. 다시 실행하면 이어 받음
```

## 가짜 캐시로 개발하기 (실제 캐시 전달 전)

```
uv run python -m src.common.make_fake_cache --out data/fake_cache
export WSS_CACHE=data/fake_cache WSS_FOLDS=data/fake_cache/folds.csv
```

`src.common.io`의 `load_index()`, `load_night()`, `load_folds()`, `expected_keys()`가 이 경로를 읽는다.
라벨 변환은 `src.common.labels.to_k(label, K)`, 시각 → epoch 변환은 `src.common.epochs`를 쓴다.
