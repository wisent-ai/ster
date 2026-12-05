#!/bin/sh
# Real test of what the program's `telemetry` does without a collector, through the
# built binary, with telemetry kept under this run's own directory:
#
#   * `status` answers unanswered before anything is chosen, `on --level`
#     and `off` keep the level in consent.json, and `off` drops the queue;
#   * the program's `request telemetry/set` sets the level as `on`/`off` do, refuses a
#     level telemetry does not know (status 1, consent unchanged) and a
#     request without a level (status 2);
#   * `export FILE` writes exactly the waiting events as one JSON array and
#     keeps them queued, and an export into a directory this account may not
#     write is refused with nothing written there;
#   * `request telemetry/status` and `telemetry/events` answer what `<program>
#     telemetry status` and `<program> telemetry events` print, and
#     `request telemetry/flush` with a plain-http collector off this machine
#     fails (status 1) naming it, every event still queued.
#
# The collector is a plain-http address on no loopback host, which
# telemetry refuses, so no detached flush starts and nothing leaves this
# machine. Sending is tests/telemetry/telemetry.sh, against the real
# collector.
#
# Usage: tests/telemetry/local.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/telemetry-local/$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
STATE="$ROOT/state"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export WISENT_TELEMETRY_HOME="$STATE" XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/xdg-state"
export WISENT_TELEMETRY_COLLECTOR_URL="http://collector.invalid/api/analytics/mobile/collect"
trap 'chmod -R u+w "$ROOT" 2>/dev/null || true' EXIT

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1
}
run() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# request EXPECTED OPERATION BODY: the body on stdin; $result is the last event.
request() {
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(printf '%s' "$3" | isolated "$BIN" request "$2" 2>"$ROOT/stderr")
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' request %s <<< %s\nexit: %s\nstdout: %s\n\n' "$2" "$3" "$status" "$out" >>"$REPORT"
  result=$(printf '%s\n' "$out" | tail -n 1)
  [ "$status" -eq "$1" ] || fail "${OWN_ID} request $2 exited $status, expected $1: $out"
  [ "$(echo "$result" | jq -r .status)" = "$1" ] || fail "the result event of $2 is not status $1: $result"
}
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }

[ "$(id -u)" != 0 ] || fail "run as an ordinary account: root ignores the read-only directory one refusal needs"

a_level_is_kept_until_it_is_changed() {
  run 0 telemetry status
  check "nothing is chosen yet" "$(echo "$out" | jq -r '[.level, .queued] | join(" ")')" "unanswered 0"
  [ ! -e "$STATE/consent.json" ] || fail "status wrote $STATE/consent.json"
  run 0 telemetry on --level errors
  check "on keeps errors" "$(jq -r .level "$STATE/consent.json")" "errors"
  run 1 workspace select no-such-set
  run 0 telemetry status
  check "the refusal waits" "$(echo "$out" | jq -r '[.level, .queued] | join(" ")')" "errors 1"
  run 0 telemetry off
  check "off keeps off" "$(jq -r .level "$STATE/consent.json")" "off"
  check "off drops what waited" "$(echo "$out" | jq -r .queued)" "0"
  [ ! -e "$STATE/queue" ] || fail "off left the queue $STATE/queue"
  passed a_level_is_kept_until_it_is_changed
}

a_request_sets_the_level() {
  request 0 telemetry/set '{"level": "usage"}'
  check "the request answers the status" "$(echo "$result" | jq -r .json.level)" "usage"
  check "the request keeps usage" "$(jq -r .level "$STATE/consent.json")" "usage"
  request 0 telemetry/set '{"level": "off"}'
  check "the request turns it off" "$(jq -r .level "$STATE/consent.json")" "off"
  before=$(cat "$STATE/consent.json")
  request 1 telemetry/set '{"level": "everything"}'
  check "an unknown level is named" "$(echo "$result" | jq -r .json.error)" \
    "setting the telemetry level to everything: telemetry knows the levels off, errors and usage; observed: got everything; it was \`${OWN_ID} request telemetry/set\`; fix: name one of off, errors or usage"
  check "the refusal names its cause" "$(echo "$result" | jq -r .json.cause.id)" "level-unknown"
  check "the consent is unchanged" "$(cat "$STATE/consent.json")" "$before"
  request 2 telemetry/set '{}'
  check "a request without a level is refused" "$(echo "$result" | jq -r .json.error)" \
    "checking the telemetry/set request: telemetry/set requires the level to report at: off, errors or usage: the request's level field is absent or blank; observed: level: \"\"; fix: give the request's level field the level to report at: off, errors or usage, as the command line takes it in --level of \`${OWN_ID} telemetry on\`, or \`${OWN_ID} telemetry off\`"
  check "the consent is still unchanged" "$(cat "$STATE/consent.json")" "$before"
  passed a_request_sets_the_level
}

an_export_writes_every_waiting_event() {
  run 0 telemetry on --level errors
  run 1 workspace select no-such-set
  run 0 telemetry show
  check "one failure waits" "$(echo "$out" | jq '.events | length')" "1"
  waiting=$(echo "$out" | jq -S -c .events)
  run 0 telemetry export "$ROOT/exported/events.json"
  check "the answer names the file" "$(echo "$out" | jq -r .file)" "$ROOT/exported/events.json"
  check "the answer counts the events" "$(echo "$out" | jq -r .events)" "1"
  check "the file holds exactly the waiting events" "$(jq -S -c . "$ROOT/exported/events.json")" "$waiting"
  [ ! -e "$ROOT/exported/events.json.partial" ] || fail "the export left its partial file"
  run 0 telemetry show
  check "the events still wait" "$(echo "$out" | jq -S -c .events)" "$waiting"
  passed an_export_writes_every_waiting_event
}

an_export_into_a_directory_it_may_not_write_is_refused() {
  mkdir -p "$ROOT/read-only"
  chmod 555 "$ROOT/read-only"
  run 1 telemetry export "$ROOT/read-only/events.json"
  chmod 755 "$ROOT/read-only"
  said "Error: keeping the exported events in $ROOT/read-only/events.json: the telemetry directory could not be written: Permission denied (os error 13); observed: directory $ROOT/read-only; it was \`${OWN_ID} telemetry export $ROOT/read-only/events.json\`; fix: make $ROOT/read-only writable by this user, or name a writable one with WISENT_TELEMETRY_HOME"
  [ -z "$(ls -A "$ROOT/read-only")" ] || fail "a refused export wrote into $ROOT/read-only"
  passed an_export_into_a_directory_it_may_not_write_is_refused
}

the_requests_answer_what_the_commands_print() {
  run 0 telemetry status
  status_printed=$(echo "$out" | jq -S -c .)
  request 0 telemetry/status '{}'
  check "telemetry/status answers the status" "$(echo "$result" | jq -S -c .json)" "$status_printed"
  run 0 telemetry events
  events_printed=$(echo "$out" | jq -S -c .)
  request 0 telemetry/events '{}'
  check "telemetry/events answers the catalogue" "$(echo "$result" | jq -S -c .json.events)" "$events_printed"
  run 0 telemetry show
  waiting=$(echo "$out" | jq -S -c .events)
  request 1 telemetry/flush '{}'
  check "the collector is named" "$(echo "$result" | jq -r .json.error)" \
    "reading the collector address from WISENT_TELEMETRY_COLLECTOR_URL: a collector address must be https://, or http:// on a loopback host; observed: WISENT_TELEMETRY_COLLECTOR_URL holds $WISENT_TELEMETRY_COLLECTOR_URL; it was \`${OWN_ID} request telemetry/flush\`; fix: set WISENT_TELEMETRY_COLLECTOR_URL to the https:// address of the Echo app collector, or unset it"
  check "its cause" "$(echo "$result" | jq -r .json.cause.id)" "collector-invalid"
  run 0 telemetry show
  check "every event still waits" "$(echo "$out" | jq -S -c .events)" "$waiting"
  passed the_requests_answer_what_the_commands_print
}

a_level_is_kept_until_it_is_changed
a_request_sets_the_level
an_export_writes_every_waiting_event
an_export_into_a_directory_it_may_not_write_is_refused
the_requests_answer_what_the_commands_print

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
