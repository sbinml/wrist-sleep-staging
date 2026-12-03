# wrist-sleep-staging

손목 심박·가속도(BID Sleep, PhysioNet v1.0.1) 기반 4단계 수면 분류. 공통 문서는 `docs/common/`, 트랙 B 계획은 [docs/partb/plan.md](docs/partb/plan.md)를 본다.

**공통 부분을 받는 사람은 [docs/common/handoff.md](docs/common/handoff.md)부터 본다.**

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

## 실행 순서 (실제 데이터)

```
bash src/common/download.sh 6
cd data/raw && unzip -q bidsleep-dataset-1.0.1.zip \
  && mv a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.1 bidsleep-dataset-1.0.1 && cd ../..
uv run python -m src.common.build_cache --raw data/raw/bidsleep-dataset-1.0.1 --out data/cache -j 6
uv run python -m src.common.make_folds                      # data/folds.csv (커밋 대상)
uv run python -m src.common.baseline                        # preds/baseline/logreg__both__4.parquet
uv run python -m src.common.evaluate preds/baseline/logreg__both__4.parquet
uv run python -m src.common.summarize                       # results/summary.csv
uv run python -m src.common.checks                          # results/checks/report.md (동결 전 검사)
uv run python -m src.common.verify_cache                    # 기준 캐시와 내용이 같은지 확인
```

## 트랙에서 쓰는 공통 함수

| 함수 | 용도 |
|---|---|
| `src.common.split.get_split(fold, val_frac, seed)` | 학습·검증·평가 피험자. 반드시 이것으로 분할하고 `.to_dict()`를 설정의 `splits`에 넣는다 |
| `src.common.preds.save_preds(df, track, model, inp, k, config)` | 예측 파일과 설정 JSON 저장 |
| `src.common.labels.to_k(label, k)` | 다섯 단계 코드 → K-class |
| `src.common.io.load_night / load_index / expected_keys` | 캐시 읽기 |

예측 파일은 캐시의 모든 (subject, night, epoch)를 담아야 하고, 하나라도 빠지면 평가 스크립트가 거부한다.
