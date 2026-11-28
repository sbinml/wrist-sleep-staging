#!/usr/bin/env bash
# BID Sleep v1.0.1 ZIP을 N개 구간으로 나눠 동시에 받고 하나로 합친다.
# 중단돼도 다시 실행하면 이어 받는다.
# 사용법: bash src/common/download.sh [구간 수=6]
set -euo pipefail

URL="https://physionet.org/content/bidsleep-dataset/get-zip/1.0.1/"
OUT_DIR="data/raw"
ZIP="$OUT_DIR/bidsleep-dataset-1.0.1.zip"
N="${1:-6}"

mkdir -p "$OUT_DIR"
TOTAL=$(curl -sIL "$URL" | awk 'tolower($1)=="content-length:"{v=$2} END{gsub("\r","",v); print v}')
[ -n "$TOTAL" ] || { echo "전체 크기를 알 수 없음" >&2; exit 1; }
CHUNK=$(( (TOTAL + N - 1) / N ))
echo "전체 $TOTAL bytes, $N 구간"

# 이미 끝난 ZIP이면 건너뜀
if [ -f "$ZIP" ] && [ "$(stat -f%z "$ZIP" 2>/dev/null || stat -c%s "$ZIP")" = "$TOTAL" ]; then
  echo "이미 받음: $ZIP"; exit 0
fi

fsize() { stat -f%z "$1" 2>/dev/null || stat -c%s "$1" 2>/dev/null || echo 0; }

get_part() {
  local i=$1 part="$OUT_DIR/zip.part$1"
  local start=$(( i * CHUNK )) end=$(( (i + 1) * CHUNK - 1 ))
  (( end >= TOTAL )) && end=$(( TOTAL - 1 ))
  local want=$(( end - start + 1 ))
  touch "$part"
  local tries=0
  while (( $(fsize "$part") < want )); do
    local have; have=$(fsize "$part")
    curl -sSL --max-time 3600 -r "$(( start + have ))-$end" "$URL" >> "$part" || true
    tries=$(( tries + 1 ))
    (( tries > 50 )) && { echo "구간 $i 실패" >&2; return 1; }
  done
  (( $(fsize "$part") == want )) || { echo "구간 $i 크기 이상" >&2; return 1; }
  echo "구간 $i 완료"
}

pids=()
for (( i = 0; i < N; i++ )); do get_part "$i" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done

cat $(for (( i = 0; i < N; i++ )); do echo "$OUT_DIR/zip.part$i"; done) > "$ZIP.tmp"
[ "$(fsize "$ZIP.tmp")" = "$TOTAL" ] || { echo "합친 크기 불일치" >&2; exit 1; }
mv "$ZIP.tmp" "$ZIP"
rm -f "$OUT_DIR"/zip.part*
echo "완료: $ZIP"
