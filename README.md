# wrist-sleep-staging

손목 심박·가속도(BID Sleep, PhysioNet v1.0.1) 기반 4단계 수면 분류. 공통 문서는 `docs/common/`, 트랙 B 계획은 [docs/track_b/plan.md](docs/track_b/plan.md)를 본다.

## 구조

코드(`src/`), 문서(`docs/`), 예측 파일(`preds/`), 결과(`results/`)가 같은 네 이름으로 나뉜다.

| 이름 | 단계 | 내용 |
|---|---|---|
| `common` | 트랙 시작 전 | 캐시 생성, fold, 분할, 평가, 기준선. 동결 대상 |
| `track_a` | 트랙 | 특징 기반 모델(로지스틱 회귀, LightGBM) |
| `track_b` | 트랙 | 시퀀스 모델(TCN, BiLSTM, Transformer) |
| `integration` | 트랙이 끝난 뒤 | 앙상블, 연결 실험, 통합 결과 |

`common`은 트랙을 import하지 않는다. 두 트랙은 `common`만 쓰고 서로를 쓰지 않는다. 두 트랙의 산출물을 함께 읽는 것은 `integration`뿐이다. 기준선의 예측과 결과는 `preds/baseline/`, `results/baseline/`에 있다.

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

## 통합: 앙상블

두 트랙의 4-class `both` 예측을 확률 단순 평균으로 합친다. 입력은 각 트랙이 fold별 검증 점수로 고른 예측 파일이다.

```
uv run python -m src.track_b.valbest          # preds/track_b/valbest__both__4.parquet
uv run python -m src.integration.ensemble     # preds/integration/avg__both__4.parquet
uv run python -m src.common.evaluate preds/integration/avg__both__4.parquet
```

트랙 A 쪽 입력 `preds/track_a/features-valbest__both__4.parquet`은 git에 없으므로 구글 드라이브에서 받아 둔다.

## 통합: 연결 실험

트랙 A의 단일 epoch 특징 7개를 트랙 B의 `tcn`에 넣는다. epoch 인코더 자리에 `Linear(7→64) + LayerNorm`을 두고, 백본과 학습 규약은 트랙 B의 것을 그대로 쓴다. 같은 특징을 밤 전체를 보는 모델에 넣으면 얼마나 오르는지 본다. 비교 대상은 `preds/track_b/tcn-noaug__both__4`다.

```
uv run --group track_b python -m src.integration.connect --evaluate   # preds/integration/tcn-featA__both__4.parquet
uv run --group track_b python -m src.integration.connect --model tcn-featA-s1 tcn-featA-s2 tcn-featA-zero --evaluate
uv run --group track_b python -m src.track_b.run --model tcn-noaug-s1 tcn-noaug-s2 --evaluate
uv run python -m src.integration.report                               # results/integration/report.md
```

둘째와 셋째 줄은 해석에 필요한 추가 실행이다. `-s1`, `-s2`는 seed를 바꾼 것이고, `-zero`는 특징을 모두 0으로 넣은 대조군이다.

입력 `data/track_a/track_a_epoch_features.parquet`도 git에 없으므로 구글 드라이브에서 받아 둔다.

결과(macro-F1 0.646, 문맥 없는 같은 특징은 0.33~0.34)를 읽을 때 주의할 점이 있다. 표는 [results/integration/report.md](results/integration/report.md) 3절에 있다.

- **오른 폭이 모두 이웃 epoch 문맥의 효과는 아니다.** 밤 전체를 보는 모델은 밤 안의 위치도 쓴다. 특징을 모두 0으로 넣은 대조군(`tcn-featA-zero`)이 0.460이다. 트랙 B의 같은 점검은 `results/track_b/checks.md`에 있다.
- **밤 전체에서 두 입력의 macro-F1은 구분되지 않는다.** seed 3개 평균으로 `tcn-featA` 0.649, `tcn-noaug` 0.652이고 seed마다 부호가 바뀐다. Wake의 F1은 세 seed 모두 `tcn-featA`가 낮다(0.61 대 0.65).
- **두 입력은 심박의 정규화가 다르다.** 트랙 A 특징의 심박은 bpm 값 그대로이고 트랙 B 입력은 밤 단위 z-score다.

아래 둘은 결과를 검증하면서 seed 0으로 한 번씩 돌려 본 값이고, 실행 결과가 저장소에 없다.

- 문맥을 ±20 epoch 이하로 제한하면 트랙 A 특징이 0.04~0.05 낮고, 심박을 밤 단위로 정규화하면 이 차이가 없어진다.
- 계획 7절에는 "선형층"이라고만 적었다. LayerNorm을 빼도 0.644로 같다.

## 트랙에서 쓰는 공통 함수

| 함수 | 용도 |
|---|---|
| `src.common.split.get_split(fold, val_frac, seed)` | 학습·검증·평가 피험자. 반드시 이것으로 분할하고 `.to_dict()`를 설정의 `splits`에 넣는다 |
| `src.common.preds.save_preds(df, track, model, inp, k, config)` | 예측 파일과 설정 JSON 저장 |
| `src.common.labels.to_k(label, k)` | 다섯 단계 코드 → K-class |
| `src.common.io.load_night / load_index / expected_keys` | 캐시 읽기 |

예측 파일은 캐시의 모든 (subject, night, epoch)를 담아야 하고, 하나라도 빠지면 평가 스크립트가 거부한다.

## 변경 기록 (2026-12-11)

### 폴더 구조를 바꿨다

트랙 이름이 모델 종류(`seq`, `features`)로 되어 있어 어느 쪽이 A고 B인지 알기 어려웠고, 문서 폴더(`partb`)와도 이름이 달랐다. 그래서 위 [구조](#구조)의 네 이름으로 통일했다.

| 전 | 후 |
|---|---|
| `src/seq/`, `docs/partb/` | `src/track_b/`, `docs/track_b/` |
| `preds/seq/`, `results/seq/` | `preds/track_b/`, `results/track_b/` |
| `tests/test_seq_*.py` | `tests/test_track_b_*.py` |
| 의존성 그룹 `seq` | `track_b` (`uv run --group track_b …`) |
| `data/seq_cache/`, `checkpoints/seq/` (git 제외) | `data/track_b/seq_cache/`, `checkpoints/track_b/` |
| `src/features/` (계획에만 있던 이름) | `src/track_a/` |
| 앙상블 위치 `src/seq/ensemble.py`, `preds/ensemble/` (계획) | `src/integration/ensemble.py`, `preds/integration/` |

데이터와 숫자는 바뀌지 않았다. 예측 파일과 설정 JSON은 내용을 고치지 않고 폴더만 옮겼고, 다시 평가한 지표는 변경 전과 같다.

옛 이름이 남아 있는 곳이 있다. 모두 일부러 둔 것이다.

- 설정 JSON 안의 `"track": "seq"`, `"track": "features"`. 구글 드라이브에 올린 사본과 같게 두려고 고치지 않았다. 평가 스크립트는 트랙을 폴더 이름에서 읽으므로 동작에는 영향이 없다.
- 구글 드라이브의 트랙 B 예측 묶음(`wss-preds-seq-v1`)과 그 안의 README. 받은 파일은 `preds/seq/`가 아니라 `preds/track_b/`에 넣는다.
- 트랙 A 노트북(`src/track_a/track_a_colab.ipynb`) 안의 `src/features/`. 아래의 고정 커밋에서 돌기 때문에 그대로 맞다.
- `src/common/preds.py` 주석의 예시 `track="features"`. `src/common/`은 동결 대상이라 고치지 않았다.

### 커밋 해시가 바뀌었고, 옛 `e067d7c`는 태그로 남겼다

같은 날 커밋 메시지를 정리하면서 `main`과 원격 브랜치의 히스토리를 다시 썼다. 파일 내용, 작성자, 날짜는 그대로지만 첫 커밋을 뺀 모든 커밋의 해시가 바뀌었다.

| 커밋 | 옛 해시 | 지금 해시 |
|---|---|---|
| 트랙 B 결과 (#6) | `e067d7c` | `48ec325` |
| 구조 정리 (#7) | `680d83f` | `4daf439` |

이전에 쓴 문서나 드라이브의 README에 적힌 `e067d7c`는 옛 해시다. 이 커밋은 `main`에는 없고 태그 **`track-a-colab-base`** 로만 남아 있다.

태그를 남긴 이유는 트랙 A의 Colab 노트북이다. 노트북 첫 셀에 `COMMIT = "e067d7c7…"`이 적혀 있어서, 저장소를 복제한 뒤 항상 이 커밋의 코드만 받아서 돈다. 공통 코드(`src/common/`), fold 배정, 패키지 버전을 그 시점으로 고정해 같은 결과가 나오게 하려는 장치다. 해시가 저장소에서 사라지면 노트북이 첫 셀에서 멈추므로 옛 커밋을 태그로 보존했다.

- **태그를 지우지 않는다.** 지우면 노트북을 다시 돌릴 수 없다.
- 태그가 가리키는 코드는 구조를 바꾸기 전 상태다(`src/seq/`, `docs/partb/`). 노트북은 그 위에 자기 코드(`src/features/colab_handoff.py`)를 써 넣고 돌기 때문에 지금의 `main`과 폴더 이름이 달라도 문제가 없다.
- 내용이 같은 지금의 커밋은 `48ec325`다. 그 시점의 코드를 보려면 `git checkout track-a-colab-base`나 `git checkout 48ec325` 어느 쪽이든 된다.
- 히스토리를 다시 쓰기 전에 저장소를 복제해 둔 곳이 있으면 다시 복제한다.
