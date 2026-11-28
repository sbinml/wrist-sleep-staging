# 동결 전 검사 결과

실행: 2026-11-28 19:43:28 · 캐시: `data/cache`

| 검사 | 판정 | 내용 |
|---|---|---|
| 피험자 수 | PASS | 47 (기준 47) |
| 밤 수 | PASS | 253 (기준 253) |
| n_epoch 합 (전문가 라벨 길이) | PASS | 218,277 (기준 218,277) |
| Unknown epoch | PASS | 2,363 (기준 2,363) |
| 평가 대상 epoch | PASS | 215,914 (기준 215,914) |
| 자동 라벨 길이 합 | PASS | 218,439 (기준 218,439) |
| 단계별 개수 합 = n_epoch | PASS | 어긋난 밤 0개 |
| 4단계 분포 대 subject.md | PASS | Wake 11.1% / Light 44.6% / Deep 18.5% / REM 25.9% |
| 두 라벨 길이가 다른 밤 | PASS | Bidslab01/4, Bidslab30/6 |
| 자동 라벨이 똑같은 밤 | PASS | Bidslab00/1 = Bidslab01/4 |
| auto_ok=0 인 밤 | PASS | Bidslab01/4, Bidslab30/6 |
| epoch 경계 (0초→1, 29.999초→1, 30초→2) | PASS | [True, True, True] |
| 캐시 신호가 [0, 30·n_epoch) 안쪽 | PASS | 구간 밖 표본 0개 |
| 캐시 신호 시각 정렬 | PASS | 역순 0곳 |
| 심박이 하나도 없는 밤 | INFO | 0박 |
| rec_start = ET 문자열의 UTC 변환 (+보정 목록) | PASS | 어긋난 밤 0개 |
| rec_start 보정이 적용된 밤 | PASS | Bidslab68/2 +3600초 |
| 원본에서 시작·끝이 함께 약 1시간 밀린 밤 = 보정 목록 | PASS | Bidslab68/2 |
| 보정 후 시작·끝이 함께 약 1시간 밀린 밤 | PASS | 0박 |
| 녹화 기간 | INFO | 2021-07-26 ~ 2022-09-18 |
| 첫 표본 − recStart 가 ±1800초 안쪽 | WARN | 중앙값 -29초, 범위 -2331~7318초; 벗어난 밤 Bidslab02/4, Bidslab14/4, Bidslab41/2, Bidslab42/1 |
| 워치 기록 끝 − 라벨 끝 | INFO | 중앙값 -2초, ±30분 안쪽 153박, 라벨 끝보다 하루 이상 더 기록된 밤 38박(여러 밤을 담은 워치 파일) |
| 서머타임 전환 전후 밤 | PASS | 2박 검사; 첫 표본 오프셋이 다른 밤 분포(-929~871초)를 벗어난 밤 0개 |
| folds.csv 피험자 = 캐시 피험자 | PASS | 47명 |
| fold 구성 | INFO | fold0: 9명 42,758epoch, fold1: 9명 42,719epoch, fold2: 10명 44,070epoch, fold3: 9명 42,378epoch, fold4: 10명 43,989epoch |
| 테스트 (평가기·경계·캐시 생성) | PASS | 25 passed in 20.87s |
| 기준선 예측 파일 평가 | PASS | macro-F1 0.3678, κ 0.1653, acc 0.3988, 218,277행 |
| 라벨 이동 진단 (동결 조건 아님) | INFO | 최고점 shift +0; -5:0.346, -4:0.350, -3:0.354, -2:0.359, -1:0.363, +0:0.368, +1:0.366, +2:0.365, +3:0.364, +4:0.361, +5:0.359 |

## 클래스 분포 (전문가 라벨, Unknown 제외)

| 단계 | epoch | % |
|---|---:|---:|
| W | 23,850 | 11.05 |
| N1 | 15,414 | 7.14 |
| N2 | 80,881 | 37.46 |
| N3 | 39,908 | 18.48 |
| REM | 55,861 | 25.87 |

4단계: Wake 11.05%, Light 44.60%, Deep 18.48%, REM 25.87%

Unknown: 2,363 (1.08%)

## rec_start 보정

```
  subject  night     rec_start_local  rec_start_fix_sec  watch_start_off_raw  watch_end_off_raw  watch_start_off  watch_end_off  hr_cov  acc_cov
Bidslab68      2 2022-08-31 23:08:31             3600.0               3546.1             3490.6            -53.9         -109.4     1.0      1.0
```

## 서머타임 전환 전후 밤

```
  subject  night     rec_start_local                 utc  utc_offset_h  offset_sec
Bidslab18      5 2022-03-13 23:39:01 2022-03-14 03:39:01          -4.0  -30.385964
Bidslab19      5 2022-03-14 00:44:15 2022-03-14 04:44:15          -4.0  -34.428945
```
