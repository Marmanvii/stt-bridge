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
BODY="$(mktemp "${TMPDIR:-/tmp}/stt-smoke-body.XXXXXX")"
HEADERS="$(mktemp "${TMPDIR:-/tmp}/stt-smoke-headers.XXXXXX")"
trap 'rm -f "$BODY" "$HEADERS"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
field() { grep -o "\"$1\":[[:space:]]*[^,}]*" "$BODY" | head -n 1 | sed "s/\"$1\":[[:space:]]*//" | tr -d '"[:space:]'; }

echo "target: $BASE"
echo "audio : $AUDIO"

curl -fsS "$BASE/health" -o "$BODY" || fail "health endpoint unreachable"
status="$(field 'status')"
[ "$status" = "ok" ] || fail "health status was $status"
apis=""
if grep -q '"deepgram"' "$BODY"; then apis="deepgram"; fi
if grep -q '"openai"' "$BODY"; then apis="${apis:+$apis,}openai"; fi
echo "model : $(field 'model')"
echo "apis  : ${apis:-(none)}"
[ -n "$apis" ] || fail "no API flavor enabled"

if [[ ",$apis," == *",deepgram,"* ]]; then
  echo "--- deepgram"
  curl -fsS -D "$HEADERS" -X POST "$BASE/v1/listen" \
    -H "Content-Type: audio/wav" --data-binary "@$AUDIO" -o "$BODY" \
    || fail "deepgram request failed"
  grep -Eq '"alternatives":[[:space:]]*\[\{' "$BODY" || fail "deepgram response has no channels"
  grep -Eq '"transcript":[[:space:]]*"[^"]' "$BODY" || fail "channel has no transcript"
  grep -q '"punctuated_word":' "$BODY" || fail "channel has no word timings"
  echo "  words: $(grep -o '"punctuated_word":' "$BODY" | wc -l | tr -d ' ')"
  echo "  duration: $(field 'duration')s, channels: $(field 'channels')"
  notes="$(grep -i '^x-stt-bridge-notes' "$HEADERS" | cut -d' ' -f2- | tr -d '\r' || true)"
  echo "  notes: ${notes:-none}"
fi

if [[ ",$apis," == *",openai,"* ]]; then
  echo "--- openai"
  curl -fsS -X POST "$BASE/v1/audio/transcriptions" \
    -F "file=@$AUDIO" -F "response_format=verbose_json" -o "$BODY" \
    || fail "openai request failed"
  grep -Eq '"text":[[:space:]]*"[^"]' "$BODY" || fail "empty transcript"
  grep -Eq '"words":[[:space:]]*\[\{' "$BODY" || fail "no word timings"
  echo "  text: $(field 'text' | cut -c1-70)"
  echo "  language: $(field 'language'), segments: $(grep -o '"start":' "$BODY" | wc -l | tr -d ' ')"
fi

echo "OK"
