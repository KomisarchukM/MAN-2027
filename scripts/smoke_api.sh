#!/usr/bin/env bash
set -euo pipefail

: "${API_URL:?Set API_URL to the ApiUrl stack output}"
: "${DEMO_PASSCODE:?Set DEMO_PASSCODE for the deployed stack}"

PYTHON="${PYTHON:-python3}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "PASS: $*"; }

post_job() {
  local passcode="$1" body="$2" output="$3"
  curl -sS -o "$output" -w '%{http_code}' \
    -X POST "${API_URL%/}/api/jobs" \
    -H "X-Demo-Passcode: ${passcode}" \
    -H 'Content-Type: application/json' \
    --data "$body"
}

get_job() {
  local date="$1" job_id="$2" output="$3"
  curl -sS -o "$output" -w '%{http_code}' \
    "${API_URL%/}/api/jobs/${date}/${job_id}" \
    -H "X-Demo-Passcode: ${DEMO_PASSCODE}"
}

json_value() {
  "$PYTHON" - "$1" "$2" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
for part in sys.argv[2].split("."):
    value = value[int(part)] if part.isdigit() else value[part]
print(value)
PY
}

init_upload() {
  local filename="$1" size="$2" output="$3"
  post_job "$DEMO_PASSCODE" \
    "{\"filename\":\"${filename}\",\"content_type\":\"application/octet-stream\",\"size_bytes\":${size}}" \
    "$output"
}

post_to_s3() {
  local response="$1" file="$2" output="$3"
  "$PYTHON" - "$response" >"$TMP/upload-fields" <<'PY'
import json, sys
upload = json.load(open(sys.argv[1]))["upload"]
print(upload["url"])
for key, value in upload["fields"].items():
    print(f"{key}={value}")
PY
  mapfile -t lines <"$TMP/upload-fields"
  local url="${lines[0]}"
  local args=()
  local line
  for line in "${lines[@]:1}"; do
    args+=(-F "$line")
  done
  curl -sS -o "$output" -w '%{http_code}' "${args[@]}" -F "file=@${file}" "$url"
}

wait_for_job() {
  local date="$1" job_id="$2" output="$3"
  local code status
  for _ in $(seq 1 90); do
    code="$(get_job "$date" "$job_id" "$output")"
    [[ "$code" == "200" ]] || fail "job-status returned HTTP $code"
    status="$(json_value "$output" status)"
    if [[ "$status" == "completed" ]]; then return 0; fi
    if [[ "$status" == "failed" ]]; then
      cat "$output"
      fail "job failed"
    fi
    sleep 2
  done
  fail "job did not finish within 180 seconds"
}

make_png() {
  "$PYTHON" - "$1" <<'PY'
import struct, sys, zlib
width = height = 32
raw = b"".join(b"\x00" + b"\xff\xff\xff" * width for _ in range(height))
def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", zlib.crc32(kind + data) & 0xFFFFFFFF
    )
payload = (
    b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(raw))
    + chunk(b"IEND", b"")
)
open(sys.argv[1], "wb").write(payload)
PY
}

if [[ "${QUOTA_RACE_ONLY:-0}" == "1" ]]; then
  RUN_QUOTA_RACE=1
else

# 1. Authentication and extension checks.
code="$(post_job wrong '{"filename":"a.png","size_bytes":10}' "$TMP/auth.json")"
[[ "$code" == "401" ]] || fail "wrong passcode returned $code"
pass "wrong passcode returns 401"

for name in sample.heic sample.rar; do
  code="$(init_upload "$name" 10 "$TMP/ext.json")"
  [[ "$code" == "400" ]] || fail "$name returned $code"
done
pass ".heic/.rar return 400"

code="$(init_upload huge.png $((16 * 1024 * 1024)) "$TMP/size.json")"
[[ "$code" == "400" ]] || fail "declared oversize returned $code"
pass "declared oversize returns 400"

# 2. Actual S3 Presigned POST size enforcement.
code="$(init_upload oversized.png 10 "$TMP/oversize-init.json")"
[[ "$code" == "200" ]] || fail "oversize test init returned $code"
dd if=/dev/zero of="$TMP/oversized.bin" bs=1M count=16 status=none
code="$(post_to_s3 "$TMP/oversize-init.json" "$TMP/oversized.bin" "$TMP/s3-oversize.xml")"
[[ "$code" == "400" ]] || fail "S3 oversized POST returned $code"
grep -q 'EntityTooLarge' "$TMP/s3-oversize.xml" || fail "S3 did not report EntityTooLarge"
pass "S3 Presigned POST blocks the oversized body"

# 3. Valid PNG end-to-end.
make_png "$TMP/sample.png"
code="$(init_upload sample.png "$(stat -c %s "$TMP/sample.png")" "$TMP/png-init.json")"
[[ "$code" == "200" ]] || fail "PNG init returned $code"
date="$(json_value "$TMP/png-init.json" date)"
job_id="$(json_value "$TMP/png-init.json" job_id)"
code="$(post_to_s3 "$TMP/png-init.json" "$TMP/sample.png" "$TMP/s3-png.out")"
[[ "$code" == "204" ]] || { cat "$TMP/s3-png.out"; fail "PNG upload returned $code"; }
wait_for_job "$date" "$job_id" "$TMP/png-result.json"
"$PYTHON" - "$TMP/png-result.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report["status"] == "completed"
assert report["summary"]["total_images"] == 1
assert report["images"][0]["cleaned_download_url"].startswith("https://")
PY
curl -sS -o "$TMP/cleaned.png" "$(json_value "$TMP/png-result.json" images.0.cleaned_download_url)"
[[ "$(head -c 8 "$TMP/cleaned.png" | od -An -tx1 | tr -d ' \n')" == "89504e470d0a1a0a" ]] || fail "cleaned download is not PNG"
pass "valid PNG writes result.json and a cleaned download"

# 4. Valid ZIP end-to-end.
"$PYTHON" - "$TMP/sample.png" "$TMP/sample.zip" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[2], "w") as archive:
    archive.write(sys.argv[1], "first.png")
    archive.write(sys.argv[1], "second.png")
PY
code="$(init_upload sample.zip "$(stat -c %s "$TMP/sample.zip")" "$TMP/zip-init.json")"
[[ "$code" == "200" ]] || fail "ZIP init returned $code"
zip_date="$(json_value "$TMP/zip-init.json" date)"
zip_job="$(json_value "$TMP/zip-init.json" job_id)"
code="$(post_to_s3 "$TMP/zip-init.json" "$TMP/sample.zip" "$TMP/s3-zip.out")"
[[ "$code" == "204" ]] || { cat "$TMP/s3-zip.out"; fail "ZIP upload returned $code"; }
wait_for_job "$zip_date" "$zip_job" "$TMP/zip-result.json"
[[ "$(json_value "$TMP/zip-result.json" summary.total_images)" == "2" ]] || fail "ZIP did not produce two images"
pass "valid ZIP writes result.json and two cleaned files"

fi

# 5. Optional deterministic quota race. Requires quota=1 and AWS CLI access.
if [[ "${RUN_QUOTA_RACE:-0}" == "1" ]]; then
  : "${BUCKET_NAME:?Set BUCKET_NAME for the quota race}"
  today="$(date -u +%F)"
  aws s3 rm "s3://${BUCKET_NAME}/limits/${today}.json" >/dev/null
  pids=()
  for i in $(seq 1 8); do
    (
      code="$(post_job "$DEMO_PASSCODE" "{\"filename\":\"race-${i}.png\",\"size_bytes\":10}" "$TMP/race-${i}.json")"
      echo "$code" >"$TMP/race-${i}.code"
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  successes="$(grep -l '^200$' "$TMP"/race-*.code | wc -l)"
  limited="$(grep -l '^429$' "$TMP"/race-*.code | wc -l)"
  [[ "$successes" == "1" && "$limited" == "7" ]] || fail "quota race: 200=$successes 429=$limited"
  count="$(aws s3 cp "s3://${BUCKET_NAME}/limits/${today}.json" - | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["count"])')"
  [[ "$count" == "1" ]] || fail "quota counter became $count"
  pass "concurrent daily-cap race returns one 200 and seven 429s"
fi

echo "All smoke checks passed."