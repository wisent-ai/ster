#!/bin/sh
# Real test that the product's privacy page describes exactly what the built binary
# can send: <program>-landing's check reads `<program> telemetry events` from this
# binary and the "What is sent" table of its telemetry page, and fails naming
# an event the product sends that the page does not describe, one the page describes
# that the product does not send, and a consent or property that differs. A change
# that makes the product send something new fails here until the page says so.
#
# Usage: tests/telemetry/events.sh
#   BINARY                the binary, default .build/kompilator/debug/<program>
#   the product's `TEST_LANDING` variable   the <program>-landing checkout, default ../<program>-landing
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
LANDING=$(own_value TEST_LANDING)
LANDING=${LANDING:-$PWD/../${OWN_ID}-landing}
[ -f "$LANDING/src/cli/check-telemetry-events.mjs" ] ||
  { echo "FAIL: $LANDING holds no src/cli/check-telemetry-events.mjs: set ${OWN_PREFIX}TEST_LANDING to the ${OWN_ID}-landing checkout" >&2; exit 1; }  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/events/$RUN"
REPORT="$ROOT/report.txt"
mkdir -p "$ROOT"
echo "revision: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
echo "landing: $LANDING at $(git -C "$LANDING" rev-parse HEAD)" >>"$REPORT"
. tests/support/isolated.sh
isolated "$BIN" telemetry events >"$ROOT/events.json"
jq -e 'length > 0 and all(.[]; (.name | length > 0) and (.consent == "errors" or .consent == "usage") and (.properties | length > 0))' \
  "$ROOT/events.json" >/dev/null || { echo "FAIL: ${OWN_ID} telemetry events is not a list of named events with a consent and properties" | tee -a "$REPORT" >&2; exit 1; }  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
if isolated node "$LANDING/src/cli/check-telemetry-events.mjs" --"$OWN_ID" "$BIN" >>"$REPORT" 2>&1; then
  echo "PASS" >>"$REPORT"
  echo "PASS: $REPORT"
else
  echo "FAIL: the privacy page and ${OWN_ID} telemetry events disagree: $(tail -n 8 "$REPORT")" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
fi
