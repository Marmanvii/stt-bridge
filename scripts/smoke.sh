#!/usr/bin/env bash
# Exercise both API flavors against a running bridge.
#
#   ./scripts/smoke.sh [base-url] [stereo-audio]
#
# Defaults to http://127.0.0.1:8477 and assets/sample-stereo.wav (Spanish on the
# left channel, English on the right). Exits non-zero on the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${1:-http://127.0.0.1:8477}"
AUDIO="${2:-assets/sample-stereo.wav}"
PY="$(command -v python3)"
BODY="$(mktemp -t stt-smoke-body)"
HEADERS="$(mktemp -t stt-smoke-headers)"
trap 'rm -f "$BODY" "$HEADERS"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
field() { "$PY" -c "import json;d=json.load(open('$BODY'));print($1)"; }

echo "target: $BASE"
echo "audio : $AUDIO"

curl -fsS "$BASE/health" -o "$BODY" || fail "health endpoint unreachable"
status="$(field 'd["status"]')"
[ "$status" = "ok" ] || fail "health status was $status"
apis="$(field '",".join(d.get("apis", []))')"
echo "model : $(field 'd["model"]')"
echo "apis  : ${apis:-(none)}"
[ -n "$apis" ] || fail "no API flavor enabled"

if [[ ",$apis," == *",deepgram,"* ]]; then
  echo "--- deepgram"
  curl -fsS -D "$HEADERS" -X POST "$BASE/v1/listen" \
    -H "Content-Type: audio/wav" --data-binary "@$AUDIO" -o "$BODY" \
    || fail "deepgram request failed"
  "$PY" - "$BODY" <<'PY' || exit 1
import json, sys
payload = json.load(open(sys.argv[1]))
channels = payload["results"]["channels"]
assert channels, "no channels returned"
for index, channel in enumerate(channels):
    alternative = channel["alternatives"][0]
    assert alternative["transcript"].strip(), f"channel {index} has no transcript"
    assert alternative["words"], f"channel {index} has no word timings"
    print(f"  channel {index}: {len(alternative['words'])} words :: {alternative['transcript'][:60]}")
print(f"  duration: {round(payload['metadata']['duration'], 2)}s, "
      f"channels: {payload['metadata']['channels']}")
PY
  notes="$(grep -i '^x-stt-bridge-notes' "$HEADERS" | cut -d' ' -f2- | tr -d '\r' || true)"
  echo "  notes: ${notes:-none}"
fi

if [[ ",$apis," == *",openai,"* ]]; then
  echo "--- openai"
  curl -fsS -X POST "$BASE/v1/audio/transcriptions" \
    -F "file=@$AUDIO" -F "response_format=verbose_json" -o "$BODY" \
    || fail "openai request failed"
  "$PY" - "$BODY" <<'PY' || exit 1
import json, sys
payload = json.load(open(sys.argv[1]))
assert payload["text"].strip(), "empty transcript"
assert payload["words"], "no word timings"
print(f"  text: {payload['text'][:70]}")
print(f"  words: {len(payload['words'])}, segments: {len(payload['segments'])}, "
      f"language: {payload['language']}")
PY
fi

echo "OK"
