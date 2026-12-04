#!/bin/sh
# Real test of how `<program> onboarding` keeps an operator's progress
# (`<program>.onboarding` and the `<program>.file` layer it uses), through the built
# binary under this run's own HOME and XDG_STATE_HOME.
#
# A first run writes the state at the journey's entry and advances it; a
# state of another journey, a state at a screen the journey does not hold,
# a state that is not JSON, a state directory this account may not write
# and a run with neither HOME nor XDG_STATE_HOME are each refused with their
# declared sentence and exit status, and the state on disk is read after it.
#
# Usage: tests/onboarding/state.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/onboarding/state-$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
STATE="$ROOT/state/$OWN_ID/first-use.json"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_STATE_HOME="$ROOT/state" XDG_DATA_HOME="$ROOT/data"
trap 'chmod -R u+w "$ROOT" 2>/dev/null || true' EXIT

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
run() {
  expected=$1
  shift
  set +e
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }

[ "$(id -u)" != 0 ] || fail "run as an ordinary account: root ignores the read-only directory one refusal needs"

a_first_run_keeps_its_progress() {
  run 0 onboarding
  [ -f "$STATE" ] || fail "a first run wrote no state at $STATE"
  [ "$(jq -r .status "$STATE")" = in_progress ] || fail "a first run's state is not in progress: $(cat "$STATE")"
  [ "$(jq -r .current_screen_id "$STATE")" = import_pairs ] \
    || fail "a first run did not advance to the import screen: $(cat "$STATE")"
  passed a_first_run_keeps_its_progress
}

a_state_of_another_journey_is_refused() {
  jq '.journey_version = "1999-01-01.1"' "$STATE" >"$ROOT/other.json"
  cp "$ROOT/other.json" "$STATE"
  run 1 onboarding
  said "Error: reading the onboarding state $STATE: the state records another journey than the one this $OWN_NAME walks: its journey_version is \"1999-01-01.1\", and this $OWN_NAME's is \"2026-09-05.1\"; observed: path: $STATE; journey_version: \"1999-01-01.1\"; fix: run \`$OWN_PROGRAM onboarding --reset\` to start this journey anew; the recorded progress belongs to another release"
  # Setup: the journey anew, for the read-back below.
  run 0 onboarding --reset
  [ "$(jq -r .journey_version "$STATE")" = 2026-09-05.1 ] || fail "--reset kept the other journey: $(cat "$STATE")"
  passed a_state_of_another_journey_is_refused
}

a_state_at_an_unknown_screen_is_refused() {
  jq '.current_screen_id = "nowhere"' "$STATE" >"$ROOT/nowhere.json"
  cp "$ROOT/nowhere.json" "$STATE"
  run 1 onboarding
  said "Error: reading the onboarding state $STATE: the state stands at screen \"nowhere\", which this journey does not hold, so the walkthrough cannot go on from it; observed: path: $STATE; current_screen_id: \"nowhere\"; the journey's screens: promise, validation, import_pairs; fix: run \`$OWN_PROGRAM onboarding --reset\` to start the journey from its first screen"
  [ "$(jq -r .current_screen_id "$STATE")" = nowhere ] || fail "a refused run changed the state"
  # Setup: the journey anew for the next test.
  run 0 onboarding --reset
  passed a_state_at_an_unknown_screen_is_refused
}

a_state_that_is_not_json_is_refused() {
  printf 'nope' >"$STATE"
  run 1 onboarding
  # The holes are the file's permission bits and the JSON reader's place and words.
  said "Error: reading the onboarding state $STATE: it is not JSON, and the onboarding state is the JSON \`$OWN_PROGRAM onboarding\` writes there (\`$OWN_PROGRAM onboarding --reset\` writes it anew): it is another kind of file, or one broken by hand; observed: path: $STATE (a file, 4 bytes, mode " \
    ", owner uid $(id -u)); the JSON reader stopped at line " \
    "; fix: name the onboarding state, which is the JSON \`$OWN_PROGRAM onboarding\` writes there (\`$OWN_PROGRAM onboarding --reset\` writes it anew), or repair the JSON of $STATE at line " ""
  [ "$(cat "$STATE")" = nope ] || fail "a refused run rewrote the state"
  # Setup: the journey anew for the next test.
  run 0 onboarding --reset
  passed a_state_that_is_not_json_is_refused
}

a_state_directory_this_account_may_not_write_is_refused() {
  mkdir -p "$ROOT/closed-state"
  chmod 555 "$ROOT/closed-state"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  set +e
  isolated XDG_STATE_HOME="$ROOT/closed-state" "$BIN" onboarding >"$ROOT/stdout" 2>"$ROOT/stderr" </dev/null
  status=$?
  set -e
  chmod 755 "$ROOT/closed-state"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  err=$(unwaited <"$ROOT/stderr")
  printf '$ XDG_STATE_HOME=%s '"${OWN_ID}"' onboarding\nexit: %s\nstderr: %s\n\n' "$ROOT/closed-state" "$status" "$err" >>"$REPORT"
  [ "$status" -eq 1 ] || fail "a read-only state directory exited $status, expected 1: $err"
  # The hole is the system's words for the directory it could not make.
  said "Error: creating the directory of the onboarding state $ROOT/closed-state/$OWN_ID/first-use.json: this account may not change $ROOT/closed-state/$OWN_ID or $ROOT/closed-state/$OWN_ID/first-use.json: their permission bits or owner keep this account out; observed: path: $ROOT/closed-state/$OWN_ID/first-use.json (absent); directory $ROOT/closed-state/$OWN_ID (absent); the progress shown is not kept, and the state that was there is unchanged; the system answered: " \
    "; fix: give this account write access to $ROOT/closed-state/$OWN_ID (\`chmod u+w $ROOT/closed-state/$OWN_ID\` as its owner), or name a path in a directory it may write"
  [ ! -e "$ROOT/closed-state/$OWN_ID" ] || fail "a refused run created $ROOT/closed-state/$OWN_ID"
  passed a_state_directory_this_account_may_not_write_is_refused
}

a_walkthrough_without_a_home_is_refused() {
  set +e
  # Neither HOME nor XDG_STATE_HOME: only PATH and the run's own TMPDIR reach the program.
  env -i PATH="$PATH" TMPDIR="$ROOT/tmp/" "$BIN" onboarding >"$ROOT/stdout" 2>"$ROOT/stderr" </dev/null
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ env -u HOME -u XDG_STATE_HOME '"${OWN_ID}"' onboarding\nexit: %s\nstderr: %s\n\n' "$status" "$err" >>"$REPORT"
  [ "$status" -eq 1 ] || fail "a run without HOME exited $status, expected 1: $err"
  said "Error: locating the onboarding state: neither XDG_STATE_HOME nor HOME is set, so there is no directory of this account to keep the walkthrough's progress in; observed: XDG_STATE_HOME: unset or empty; HOME: unset or empty; fix: set XDG_STATE_HOME, or HOME, to the directory the progress lives under: \$XDG_STATE_HOME/$OWN_ID, else ~/.local/state/$OWN_ID"
  passed a_walkthrough_without_a_home_is_refused
}

# Progress an earlier the product kept in onboarding.json, the shared journey
# runtime's file (the star request), is moved to first-use.json; a second copy
# there once first-use.json exists is set aside; the runtime's own journey
# state there is left as it is.
progress_in_the_shared_journey_file_is_moved_out() {
  shared="$ROOT/state/$OWN_ID/onboarding.json"
  mv "$STATE" "$shared"
  journey=$(jq -r .journey_id "$shared")
  run 0 onboarding
  [ ! -e "$shared" ] || fail "the shared journey file still holds the walkthrough's progress: $(cat "$shared")"
  [ "$(jq -r .journey_id "$STATE")" = "$journey" ] || fail "the progress did not reach $STATE: $(cat "$STATE")"
  cp "$STATE" "$shared"
  run 0 onboarding
  [ ! -e "$shared" ] || fail "a second copy of the progress stayed in the shared journey file"
  [ -f "$ROOT/state/$OWN_ID/first-use.previous.json" ] || fail "the second copy was not set aside as first-use.previous.json"
  printf '{"bundles":{},"progress":{},"events":{}}' >"$shared"
  run 0 onboarding
  [ "$(cat "$shared")" = '{"bundles":{},"progress":{},"events":{}}' ] || fail "the shared runtime's own state was changed: $(cat "$shared")"
  passed progress_in_the_shared_journey_file_is_moved_out
}

a_first_run_keeps_its_progress
a_state_of_another_journey_is_refused
a_state_at_an_unknown_screen_is_refused
a_state_that_is_not_json_is_refused
a_state_directory_this_account_may_not_write_is_refused
a_walkthrough_without_a_home_is_refused
progress_in_the_shared_journey_file_is_moved_out

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
