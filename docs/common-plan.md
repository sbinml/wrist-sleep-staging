# 공통 부분 작업 계획 (윤성빈)

작성일: 2026-11-28 · 기한: 2026-11-30(월) 동결
범위는 [role.md](role.md) 2절, 형식은 [plan.md](plan.md) 3절, 검사는 plan.md 5절을 따른다.

## 0. 결정 사항: 캐시와 평가에 담는 epoch

| 항목 | 결정 |
|---|---|
| 밤의 길이 | `n_epoch = len(label_expert)`. 신호도 `[0, 30·n_epoch)`초로 자른다 |
| 평가 대상 | 전문가 라벨이 Unknown이 아닌 epoch 전부 |
| 기준 수치 | 47명, 253박, 218,277 epoch, Unknown 2,363개 제외 **215,914 epoch** |
| 자동 라벨 | 원래 길이 그대로 보존(`label_auto`의 길이는 `n_epoch`와 다를 수 있음) |
| 예측 파일 행 수 | 캐시의 (subject, night, epoch) 전체 = 218,277행. Unknown 행도 넣고 평가에서만 뺀다 |

**근거.** 공개 원본에서 두 라벨의 길이가 다른 밤이 둘 있다(외부 집계, 2단계에서 직접 다시 센다).

| 기록 | 전문가 라벨 | 자동 라벨 |
|---|---:|---:|
| Bidslab01 / 4 | 771 | 935 |
| Bidslab30 / 6 | 851 | 849 |
| 253박 합계 | 218,277 | 218,439 |

기존 문서의 218,275는 밤마다 두 라벨 중 짧은 쪽을 합한 값이다. 주 실험의 정답은 전문가 라벨이므로 전문가 라벨 길이를 기준으로 한다.

**불일치 두 밤의 자동 라벨 (11/28 확인, 두 밤을 자동 라벨 실험에서 뺀다).** 해당 `labels.mat`을 직접 받아 겹치는 구간의 일치율을 쟀다. 같은 길이인 Bidslab00/1의 두 라벨 일치율은 0.928이다.

| 기록 | 앞쪽 정렬 | 뒤쪽 정렬 | 가장 잘 맞는 위치 | 판단 |
|---|---:|---:|---|---|
| Bidslab01/4 | 0.219 | 0.510 | 162 epoch 밀었을 때 0.514 | 자동 라벨이 **Bidslab00/1의 `dreem_label`과 바이트 단위로 같다.** 다른 밤 파일이 잘못 들어간 것 |
| Bidslab30/6 | 0.807 | 0.826 | 1 epoch 밀었을 때 0.832 | 대응이 불분명 |

- 두 밤 모두 전문가 라벨과 신호는 정상으로 보고 주 실험에 그대로 쓴다.
- 자동 라벨 불일치 분석과 자동 라벨 재학습(트랙 A)에서만 두 밤을 뺀다. `index.csv`의 `auto_ok` 열로 표시한다.
- 전체 원본을 받은 뒤 253박의 `dreem_label`끼리 같은 배열이 또 있는지 검사한다(7단계).
- Bidslab01/4의 전문가 라벨 끝 11 epoch(760~770번째 배열 값)은 Unknown이다.
- `recStart`는 `'2021-12-02 23:11:25'` 형식의 문자열(`<U19`)이다. 라벨은 `uint8`, shape `(1, n)`이다.

### 원본 문제와 처리 (11/28 전체 원본 확인)

v1.0.0과 v1.0.1의 파일 761개는 SHA256이 모두 같다. 웹에서 이 데이터의 오류 보고는 찾지 못했다(PhysioNet 페이지·README·GitHub 검색).

| 기록 | 문제 | 처리 | `index.csv` |
|---|---|---|---|
| Bidslab68/2 | 워치 첫 표본이 라벨 시작보다 +59분, 마지막 표본이 라벨 끝보다 +58분. 시작과 끝이 함께 약 1시간 밀린 밤은 253박 중 이 밤뿐 | 캐시 생성 시 신호를 자르기 전에 `rec_start`에 +3600초 보정 | `rec_start_fix_sec=3600` |
| Bidslab01/4 | 자동 라벨이 Bidslab00/1의 것과 바이트 단위로 같음 | 자동 라벨 실험에서 제외 | `auto_ok=0` |
| Bidslab30/6 | 자동 라벨이 전문가 라벨보다 2개 짧고 대응이 불분명 | 자동 라벨 실험에서 제외 | `auto_ok=0` |
| Bidslab16/2, 42/1, 42/3, 42/4 | motion.csv 끝이 줄 중간에서 잘림. 가속도가 있는 epoch 비율은 각각 24%, 30%, 1%, 100% | 잘린 마지막 줄만 버림. 빈 epoch은 결측 | `n_acc_malformed=1`, `acc_cov` |
| Bidslab42/3 | hr.csv 마지막 줄에 값이 없음 | 그 줄만 버림 | `n_hr_malformed=1` |
| 38박 (예: Bidslab68/1) | 워치 파일이 라벨 끝보다 하루 넘게 더 기록됨. 다음 밤 신호가 이전 밤 파일에도 들어 있음 | 라벨 구간으로 자르므로 캐시에는 영향 없음. 같은 피험자는 같은 fold라 누수도 없음 | `watch_end_off` |

참고로 hr.csv 253개는 모두 마지막 줄 끝에 줄바꿈이 없지만 그 줄은 온전하므로 유지한다.

**Bidslab68/2 보정 근거.** 원본 시각에서는 이 밤의 Wake 19개 epoch이 모두 워치 기록 밖에 있다. +3600초 보정 후에는 다음이 맞는다.
- 단독 각성 epoch 17에서만 움직임이 약 50배 튄다.
- 각성 구간 102~106에서 심박이 106 bpm까지 오르고, 밤 전체에서 움직임이 가장 큰 두 epoch(103, 104)이 이 구간에 있다.
- Bidslab68 전체를 학습에서 뺀 기준선의 κ가 0.063 → 0.155로 오른다. 두 조건에서 모두 신호가 있는 같은 675개 epoch만 봐도 0.053 → 0.147이다.
- 같은 피험자의 다른 밤과 정상 밤(Bidslab00/1)은 같은 보정에서 κ가 떨어진다.

확인된 것은 두 기록의 상대 시차다. 어느 장비의 시각이 틀렸는지는 원본만으로 확정할 수 없다. 사람이 동부시간 문자열로 변환한 `recStart` 쪽일 가능성이 높지만 단정하지 않는다. 120 epoch(3600초)은 합리적인 보정값이고, 30초 단위까지 입증된 값은 아니다. 보정 후 워치는 라벨보다 54초 먼저 시작해 109초 먼저 끝난다.

**보고서 표기.** "기록 경계에서 약 1시간의 상대 시차가 관찰되어 보정했다." 주 결과는 보정한 253박으로 내고, 민감도 분석으로 이 밤을 평가에서 제외한 결과(`evaluate.py --exclude-nights Bidslab68/2`, 다시 학습하지 않고 같은 예측에서 그 밤만 빼고 계산)를 함께 싣는다. 기준선에서는 두 결과의 macro-F1이 0.3678로 같다.

**첫 표본이 recStart와 30분 넘게 떨어진 나머지 4박**(Bidslab02/4, 14/4, 41/2, 42/1)은 워치를 늦게 켜거나 일찍 켠 경우로 판단했다. 14/4·02/4는 보정하지 않았을 때 가장 잘 맞고, 14/4는 끝 시각이 정상(−28초)이다. 41/2는 심박만 일찍 시작했다. 42/1은 motion 파일이 잘려 판단 근거가 적지만 1시간 패턴은 없다. 보정하지 않는다.

## 1. 원본에 대해 확인된 것 (PhysioNet README 기준)

| 항목 | 내용 |
|---|---|
| 구조 | `BidslabXX/{밤 번호}/{motion.csv, hr.csv, labels.mat}`. 피험자 폴더 47개, 번호는 00~68에서 띄엄띄엄 |
| `hr.csv` | 헤더 없음. `Unix 초(float), bpm`. 약 0.2 Hz, 불규칙 |
| `motion.csv` | 헤더 `Timestamp,x,y,z`. Unix 초(float), 단위 g. 샘플링 주파수는 README에 없음 |
| `labels.mat` | `recStart`(미국 동부시간), `dreem_label`(자동), `expert_label`(전문가) |
| 라벨 코드 | Wake 0, N1 1, N2 2, N3 3, REM 4, Unknown 5 |
| 정렬 | epoch k는 `[recStart + 30(k−1), recStart + 30k)` |
| 기간 | recStart 2021-07-26 ~ 2022-09-18 (외부 집계). 2022-03-13 서머타임 전환일에 시작한 기록이 있음 |
| 크기 | ZIP 5.9 GB, 해제 후 27.9 GB. `SHA256SUMS.txt` 제공 |

## 2. 단계별 작업

### 1단계. 저장소 준비와 다운로드 시작 (11/28)

- `.gitignore`에 `data/raw/`, `data/cache/`, `preds/`의 큰 파일, `.venv/` 추가
- `uv`로 Python 3.11 환경 생성. 의존성: numpy, pandas, pyarrow, scipy, h5py, scikit-learn, matplotlib, pytest
- 다운로드를 가장 먼저 백그라운드로 시작한다.
  ```
  wget -r -N -c -np -nH --cut-dirs=3 -P data/raw https://physionet.org/files/bidsleep-dataset/1.0.1/
  ```
  끝나면 `SHA256SUMS.txt`로 무결성을 확인한다.

### 2단계. 원본 탐색 (11/28)

`src/common/inspect_raw.py`로 확인한다.

- 253박 전체의 두 라벨 길이를 세어 0절의 표(218,277 / 218,439, 불일치 2박)와 맞는지
- 불일치 두 밤의 앞쪽·뒤쪽 정렬 일치율(0절)
- `recStart` 타입과 예시 값, 실제 날짜 범위
- 신호 시각 범위가 `[0, 30·n_epoch)` 밖으로 얼마나 나가는지
- 가속도·심박 샘플 간격 분포
- `첫 표본 시각 − recStart`. 3600초 근처면 시간대 변환이 틀린 것

### 3단계. 공통 캐시 (11/29)

`src/common/build_cache.py`: 원본 → `data/cache/{subject}/{night}.npz`

| 키 | 처리 |
|---|---|
| `rec_start` | `zoneinfo("America/New_York")`로 동부시간 → Unix 시각 |
| `hr_t`, `hr_bpm` | `t − rec_start`(float64 초), bpm(float32). `[0, 30·n_epoch)` 안쪽만. 보간 없음 |
| `acc_t`, `acc_xyz` | 같은 구간, (N, 3) float32 |
| `label_expert` | int8, 길이 `n_epoch`. 0~4 다섯 단계 코드, Unknown(5) → −1 |
| `label_auto` | int8, 원래 길이 그대로. 같은 코드 변환 |

- 시각 → epoch 변환은 `src/common/epochs.py`의 `to_epoch(t) = floor(t / 30) + 1` 하나만 쓴다.
- `np.savez_compressed`, 피험자 단위 병렬 처리.
- `data/cache/index.csv`(밤마다 한 줄): `subject, night, rec_start, rec_start_local, n_epoch, n_auto, auto_ok, n_unknown, n_W, n_N1, n_N2, n_N3, n_REM, n_hr, n_acc, n_hr_dropped, n_acc_dropped, dst_day`. 팀원은 이 파일로 수치를 다시 계산할 수 있다.

`src/common/labels.py`: 다섯 단계 코드 → K-class 변환. −1은 그대로 −1.

| K | 변환 (0 W, 1 N1, 2 N2, 3 N3, 4 REM) |
|---|---|
| 2 | W→0, N1·N2·N3·REM→1 |
| 3 | W→0, N1·N2·N3→1, REM→2 |
| 4 | W→0, N1·N2→1, N3→2, REM→3 |
| 5 | 그대로 |

`src/common/io.py`: `load_night()`, `list_nights()`, `expected_keys()`(캐시 기준 전체 `(subject, night, epoch)`).

### 4단계. fold 파일과 분할 함수 (11/29)

`src/common/make_folds.py` → `data/folds.csv` (`subject, fold`)

- 47명을 seed 고정(20261128)으로 10/10/9/9/9명 배정. fold별 epoch 수 차이가 크면 밤 수 기준 greedy 균형 배정으로 바꾼다.
- 결과는 git에 커밋한다.

`src/common/split.py`: `get_split(fold, val_frac, seed)` → 학습·검증·평가 피험자 집합.

- 검증 집합은 학습 fold 안에서 피험자 단위로 떼어 낸다.
- 세 집합의 교집합이 비었는지, 합이 47명인지 assert한다.
- 두 트랙 모두 이 함수로만 분할하고, 학습 때 사용한 피험자 목록을 설정 JSON에 남긴다. 예측 파일의 `fold` 열은 전체로 학습한 모델도 올바르게 써낼 수 있어서 누수 검사는 학습 시점의 이 함수가 맡는다.

### 5단계. 평가 스크립트 (11/29)

`src/common/evaluate.py preds/{트랙}/{이름}.parquet` → `results/{트랙}/{이름}/`

1. **형식 검사**(하나라도 실패하면 중단)
   - 열 이름, K가 파일명과 일치, `p_*` 합이 1
   - 예측 키 집합 = `expected_keys()`. 빠진 행과 남는 행이 모두 0이고 중복 없음
   - `y_true == labels.to_k(label_expert, K)`가 모든 행에서 성립
   - 각 행의 `fold`가 `folds.csv`의 해당 피험자 fold와 일치
   - 설정 JSON이 있으면 학습 피험자와 평가 피험자의 교집합이 비었는지 확인
2. **지표**(`y_true = −1` 제외): macro-F1, Cohen's κ, 정확도, 단계별 F1, 혼동행렬 → `metrics.json`, `confusion.png`
3. **피험자별 macro-F1** → `per_subject.csv`, 상자그림
4. **수면시간 오차**: 밤마다 정답이 알려진(`y_true ≠ −1`) 같은 epoch 집합에서 정답과 예측 argmax를 각각 합산해 총 수면시간·단계별 시간(분)과 오차를 낸다 → `per_night_time.csv`, Bland–Altman 그림
5. `src/common/summarize.py`: 결과 여러 개를 결과표로 모은다.

`tests/test_evaluate.py`: 정답 확률 → F1=1, 무작위 → κ≈0, 행 하나 누락·`y_true` 변조·fold 변조 → 각각 형식 검사 실패.

### 6단계. 로지스틱 회귀 기준선 (11/29)

`src/common/baseline.py` → `preds/baseline/logreg__both__4.parquet` + 같은 이름의 `.json` 설정

- 특징: 밤 단위 z-score 심박의 평균·표준편차, 가속도 크기의 평균·표준편차, 각도 변화량, 그리고 결측 표시(`hr_missing`, `acc_missing`)
- 표본이 없는 epoch의 특징은 NaN으로 두고 결측 표시를 붙인다. `SimpleImputer(median) → StandardScaler → LogisticRegression(class_weight="balanced")` 파이프라인을 fold마다 학습 피험자로만 적합한다. 그래서 신호가 빈 epoch도 예측 행에 들어간다.
- 분할은 `get_split()`으로 한다. 튜닝은 하지 않는다.

### 7단계. 동결 전 검사 (11/30)

`src/common/checks.py` 하나로 돌리고 결과를 `results/checks/`에 남긴다. 검수는 팀원이 결과를 보고 한다.

| 검사 | 방법 | 통과 기준 |
|---|---|---|
| 규모 | `index.csv` 집계 | 47명, 253박, `n_epoch` 합 218,277, Unknown 2,363, 평가 대상 215,914 |
| 클래스 분포 | `index.csv` 단계별 개수 | 집계값을 기록하고 subject.md의 비율과 대조. 차이가 있으면 문서를 집계값으로 고친다 |
| 라벨 길이 | 두 라벨 길이 비교 | 불일치가 0절의 2박뿐이고, 대응 확인 결과가 기록돼 있음 |
| 1시간 시차 | 워치 기록의 시작·끝이 라벨 시작·끝보다 함께 ±1시간(±5분) 밀린 밤 | 원본 기준으로는 보정 목록(Bidslab68/2)과 같고, 보정 후에는 0박 |
| 자동 라벨 중복 | 253박의 `dreem_label`을 서로 비교 | 같은 배열이 Bidslab01/4–Bidslab00/1 한 쌍뿐(더 있으면 `auto_ok=0`으로 추가) |
| epoch 경계 | `tests/test_epochs.py` | 0초 → 1, 29.999초 → 1, 30초 → 2, `30·n_epoch`초 → 구간 밖(캐시에 없음) |
| 시간대 | 실제 기록 날짜에서 서머타임 전환일(2021-11-07, 2022-03-13 등)을 찾아 그 전후 밤의 `rec_start` UTC 변환과 `첫 표본 − rec_start`를 비교. 전환일 당일 기록은 개별 확인 | 검사 대상이 1박 이상이고, 전환 전후로 1시간 차이가 나지 않음 |
| 평가기 | `tests/test_evaluate.py` | 전부 통과 |
| 정렬(진단용) | 라벨을 −5…+5 epoch 밀어 기준선 재실행 → macro-F1 그래프 | 동결 조건 아님. 0 근처가 최고가 아니면 원인을 조사 |

통과하면 `git tag common-v1`으로 동결하고 팀원에게 전달한다.

## 3. 팀원에게 전달하는 방법

- 코드와 `folds.csv`는 git으로 넘기고, 캐시는 git에 넣지 않는다.
- GPU 서버에서는 원본을 직접 받고 `build_cache.py`를 다시 돌린다. `index.csv`를 비교해 같은 캐시인지 확인한다.
- `src/common/make_fake_cache.py`(같은 형식, 피험자 5명분 난수, 자동 라벨 길이가 다른 밤 1개 포함)를 11/28 중 먼저 커밋한다.
- `README.md`에 실행 순서(환경 → 다운로드 → 캐시 → fold → 기준선 → 평가)를 적는다.

## 4. 일정

| 날짜 | 작업 | 끝 기준 |
|---|---|---|
| 11/28(토) | 1·2단계, 가짜 캐시 생성기 | 다운로드 진행 중, 라벨 길이 재집계 완료 |
| 11/29(일) | 3~6단계 | 기준선 결과가 평가 스크립트를 통과 |
| 11/30(월) | 7단계, README, 팀원 검수 | 검사 통과, `common-v1` 태그 |
