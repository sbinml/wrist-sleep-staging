# 공통 부분 전달 (common-v1)

작성일: 2026-11-28 · 작성: 윤성빈 · 검수와 동결: 11/30(월)

공통 캐시, fold 파일, 평가 스크립트, 로지스틱 회귀 기준선이 실제 데이터로 완성됐다. 동결 전 검사(`results/checks/report.md`)는 FAIL 없이 통과했다. 이 문서대로 받고, 검수하고, 자기 트랙 코드를 붙이면 된다.

## 1. 받는 것

| 무엇 | 어디서 | 내용 |
|---|---|---|
| 코드 | GitHub `main` 브랜치 (검수 후 태그 `common-v1`으로 동결) | `src/common/`, `tests/`, `pyproject.toml`, `uv.lock` |
| fold 파일 | 저장소 `data/folds.csv` | 47명 → 5 fold (9/9/10/9/10명) |
| 공통 캐시 | [구글 드라이브 공유 폴더](https://drive.google.com/drive/folders/1vNW1EskIaVqUdS4Fgz6Y-DeuG8YJDsgx?usp=drive_link)(방법 A) 또는 원본에서 직접 생성(방법 B) | `data/cache/` 253개 `.npz` + `index.csv`, 3.0 GB |
| 검사 결과 | 저장소 `results/checks/` | `report.md`, 기준 `index.csv`, `cache_manifest.csv`(밤별 내용 해시), 라벨 이동 진단 |
| 기준선 결과 | 저장소 `preds/baseline/*.json`, `results/baseline/` | 예측 파일(`.parquet`)은 git에 없으므로 필요하면 다시 만든다(10초) |

캐시는 PhysioNet BID Sleep v1.0.1(Open Data Commons Attribution License v1.0)에서 만든 것이다. 다시 배포하거나 보고서에 쓸 때는 출처를 밝힌다.

원본 데이터는 git에 없다. 원본이 필요하면 `bash src/common/download.sh`로 받는다(6.35 GB).

## 2. 시작하기

```
git clone https://github.com/sbinml/wrist-sleep-staging.git && cd wrist-sleep-staging
uv sync                            # Python 3.13, 의존성 설치
uv run pytest                      # 25개 통과해야 함
```

캐시는 둘 중 하나로 받는다.

**방법 A. 캐시 파일을 받는다 (빠름).** [구글 드라이브 공유 폴더](https://drive.google.com/drive/folders/1vNW1EskIaVqUdS4Fgz6Y-DeuG8YJDsgx?usp=drive_link)에서 `wss-cache-common-v1.tar`(3.1 GB)와 `wss-cache-common-v1.tar.sha256`을 받아 저장소 루트에 두고 푼다.

```
shasum -a 256 -c wss-cache-common-v1.tar.sha256    # 5ee22a66ae0d…d830
tar -xf wss-cache-common-v1.tar -C data             # data/cache/ 가 생긴다
```

**방법 B. 원본에서 직접 만든다 (재현성 확인을 겸함).** GPU 서버처럼 회선이 빠른 곳에서 권장한다.

```
bash src/common/download.sh 6
cd data/raw && unzip -q bidsleep-dataset-1.0.1.zip \
  && mv a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.1 bidsleep-dataset-1.0.1 && cd ../..
uv run python -m src.common.build_cache -j 8          # 1~2분
```

**어느 방법이든 마지막에 확인한다.**

```
uv run python -m src.common.verify_cache              # "결과: 같은 캐시" 가 나와야 함
```

npz 바이트가 아니라 배열 내용을 기준 해시(`results/checks/cache_manifest.csv`)와 비교한다. 같은 코드로 다시 만든 캐시는 내용 해시가 같다.

## 3. 캐시와 정답의 정의

| 항목 | 정의 |
|---|---|
| 파일 | `data/cache/{subject}/{night}.npz` |
| 밤의 길이 | `n_epoch = len(label_expert)`. 신호도 `[0, 30·n_epoch)`초 안쪽만 담았다 |
| `hr_t`, `acc_t` | `rec_start` 기준 초(float64). 보간하지 않은 원표본 |
| `hr_bpm` / `acc_xyz` | float32, bpm / (N, 3) g. 가속도는 약 50 Hz |
| `label_expert` | int8, 0 W · 1 N1 · 2 N2 · 3 N3 · 4 REM · −1 Unknown. **정답** |
| `label_auto` | 자동(Dreem) 라벨, 같은 코드. 원래 길이 그대로라 `n_epoch`와 다를 수 있다 |
| epoch 번호 | `floor(t / 30) + 1`, 1부터. `src/common/epochs.py` |
| 규모 | 47명, 253박, 218,277 epoch. Unknown 2,363개를 뺀 **215,914 epoch이 평가 대상** |

`index.csv`(밤마다 한 줄)에 자주 쓰는 열이 있다.

| 열 | 뜻 |
|---|---|
| `n_epoch`, `n_unknown`, `n_W` … `n_REM` | 전문가 라벨 개수 |
| `auto_ok` | 0이면 자동 라벨을 쓰지 않는다 |
| `hr_cov`, `acc_cov` | 표본이 하나 이상 있는 epoch의 비율 |
| `rec_start_fix_sec` | 시차 보정값(Bidslab68/2만 3600) |

## 4. 원본 문제와 처리

자세한 근거는 `docs/common/common-plan.md` 0절에 있다. 트랙 작업에 영향을 주는 것만 적는다.

| 기록 | 문제 | 트랙에서 할 일 |
|---|---|---|
| Bidslab68/2 | 워치와 라벨 사이에 약 1시간 시차가 있어 캐시에서 보정했다 | 없음. 보고서 결과는 보정 상태로 내고, 이 밤을 평가에서 제외한 결과(`--exclude-nights Bidslab68/2`)도 함께 낸다 |
| Bidslab01/4, 30/6 | 자동 라벨이 잘못되었거나 대응이 불분명하다 | 자동 라벨 실험(트랙 A)에서 `auto_ok == 0`인 밤을 뺀다 |
| Bidslab16/2, 42/1, 42/3 | motion.csv가 잘려 가속도가 밤의 일부에만 있다(42/3은 1%) | 결측으로 처리한다 |
| 여러 밤 | 워치가 늦게 켜지거나 끊겨 신호가 빈 epoch이 있다(`hr_cov`, `acc_cov` 하위 5%가 각각 0.86, 0.81) | **빈 epoch도 예측 행에 넣는다.** 결측 처리는 각 트랙 몫이다 |

## 5. 트랙 코드가 지킬 것

**분할.** `get_split()`으로만 나눈다. 평가 fold는 조기 종료나 하이퍼파라미터 선택에 쓰지 않는다.

```python
from src.common.split import get_split
sp = get_split(fold, val_frac=0.15, seed=0)   # sp.train / sp.val / sp.test : 피험자 목록
```

**예측 파일.** `save_preds()`로 저장한다. 각 fold에서 **실제로 사용한** `sp.to_dict()`를 모아 `config["splits"]`에 넣는다. 평가 스크립트는 이 목록에서 학습·검증·평가 피험자가 겹치는지 검사한다. 실제 학습에 어떤 피험자를 썼는지는 평가 스크립트가 알 수 없으므로, 학습에 쓴 `sp`를 그대로 기록하는 것이 핵심이다. `splits`가 없으면 경고만 남기고 평가를 계속하므로 누수 검사가 빠진다.

```python
import pandas as pd
from src.common.preds import save_preds
from src.common.split import get_split

parts, splits = [], []
for fold in range(5):
    sp = get_split(fold, val_frac=0.15, seed=0)
    model = train_model(sp.train, sp.val)        # 트랙 코드: 학습·검증 피험자만 사용
    parts.append(predict_df(model, sp.test, fold))  # 트랙 코드: 평가 피험자의 모든 epoch 예측
    splits.append(sp.to_dict())                  # 이 fold에서 실제로 쓴 분할을 기록

df = pd.concat(parts, ignore_index=True)         # 5개 fold를 합쳐야 218,277행이 된다
save_preds(df, track="track_b", model="tcn", inp="both", k=4,
           config={"seed": 0, "splits": splits})
# → preds/track_b/tcn__both__4.parquet + .json
```

- `df` 열: `subject, night, epoch, fold, y_true, p_0 … p_{K-1}`
- 행은 캐시의 모든 (subject, night, epoch), 즉 218,277행이다. Unknown과 신호가 빈 epoch도 넣는다. 평가 스크립트는 한 행이라도 빠지면 거부하므로, **한 fold만의 예측 파일은 평가할 수 없다.** 5개 fold를 모두 돌려 합친 뒤 평가한다.
- `y_true`는 `to_k(label_expert, K)`다. 클래스 순서는 `src/common/labels.py`의 `CLASS_NAMES`를 따른다.
- 입력 이름은 `hr`, `acc`, `both`, K는 2·3·4·5다.

**평가.** 보고서 숫자는 모두 여기서 나온 것만 쓴다.

```
uv run python -m src.common.evaluate preds/track_b/tcn__both__4.parquet
uv run python -m src.common.evaluate preds/track_b/tcn__both__4.parquet --exclude-nights Bidslab68/2
uv run python -m src.common.summarize          # results/summary.csv
```

평가 스크립트는 행 누락·중복, 틀린 `y_true`, 틀린 fold, 설정 JSON `splits`의 학습·검증·평가 피험자 겹침, 확률 이상이 있으면 거부한다. `--exclude-nights`는 다시 학습하지 않고, 같은 예측 파일에서 그 밤만 평가에서 제외해 점수를 다시 낸다(형식 검사는 전체 기준).

**그 밖의 규칙**
- 전체 데이터에 맞추는 변환(표준화, 결측 대체 등)은 학습 피험자로만 맞춘다. 밤 하나 안에서 하는 정규화는 라벨을 안 쓰면 괜찮다.
- `src/common/`, 캐시, `folds.csv`는 고치지 않는다. 고칠 일이 생기면 둘이 합의한다. agent에게 일을 맡길 때도 수정 금지로 지시한다.
- 자기 디렉터리(`src/track_a/` 또는 `src/track_b/`)에서만 작업하고, seed를 고정한다.
- git에는 코드, 설정 JSON(`preds/**/*.json`), 결과 요약(`results/**/*.json`, `*.csv`)만 올린다. 예측 파일(`.parquet`), 모델 가중치(`*.pt`, `*.ckpt` 등), 실험 로그(`wandb/`, `lightning_logs/` 등)는 `.gitignore`로 막혀 있다. 12/7 예측 파일 교환은 [같은 구글 드라이브 폴더](https://drive.google.com/drive/folders/1vNW1EskIaVqUdS4Fgz6Y-DeuG8YJDsgx?usp=drive_link)로 한다.
- 캐시 없이 골격을 짤 때는 가짜 캐시를 쓴다.
  ```
  uv run python -m src.common.make_fake_cache --out data/fake_cache
  export WSS_CACHE=data/fake_cache WSS_FOLDS=data/fake_cache/folds.csv
  ```

**참고: 기준선.** `src/common/baseline.py`. epoch 특징 7개, `SimpleImputer → StandardScaler → LogisticRegression(class_weight="balanced")`. 4-class `both`에서 macro-F1 0.368, κ 0.165, 정확도 0.399. 흐름 확인용이다. 트랙 A는 `epoch_features()`에서 출발할 수 있다.

## 6. 검수 (11/30, 팀원)

코드는 이미 `main`에 있다. 아래를 확인하고 결과를 알려 주면 그날 `main`에 `common-v1` 태그를 붙여 동결한다. 고칠 점이 나오면 공통 담당자가 별도 PR로 고친 뒤 태그를 붙인다.

- [ ] `uv run pytest` 25개 통과
- [ ] `verify_cache`가 "같은 캐시" (방법 B로 직접 만들었다면 재현성 확인까지 된 것)
- [ ] `results/checks/report.md`에 FAIL이 없다. 남은 WARN 1개(첫 표본이 recStart와 30분 넘게 떨어진 4박)는 원인이 확인된 것이다(common-plan.md 0절)
- [ ] 규모: 47명, 253박, 218,277 epoch, 평가 대상 215,914. 분포 W 11.1 / Light 44.6 / Deep 18.5 / REM 25.9%
- [ ] 시각 정렬: epoch 경계 테스트 통과, 서머타임 전환 전후 2박 정상, 라벨 이동 진단이 0에서 최고(`results/checks/label_shift.png`)
- [ ] Bidslab68/2 보정 근거(common-plan.md 0절)에 동의한다
- [ ] 자기 트랙 골격을 실제 캐시로 한 fold 돌려 학습부터 예측 생성까지 된다(가능하면). 공통 평가는 5개 fold 예측을 합친 뒤에 실행한다

`checks`를 직접 다시 돌리려면 기준선 예측 파일을 먼저 만든다.

```
uv run python -m src.common.make_folds    # data/folds.csv 와 같은지 git diff 로 확인
uv run python -m src.common.baseline
uv run python -m src.common.checks        # 라벨 이동 진단 포함 2~3분
```
