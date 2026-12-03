#!/bin/sh
# Real test of tests/docs/named-commands.sh, the check that every program
# command a document names in a code block is one the program has (prevention of
# defect class 9b1dc108, class record B92B7811), through the built binary.
#
#   * README.md and every page under docs/ name only commands the program has;
#   * a page this run writes two folders below its own directory, naming
#     The program's `vector frobnicate` (vector has subcommands and frobnicate is none
#     of them), is refused with its file, its line and the exit status of
#     The program's `vector frobnicate --help`, and the check exits 1, while the
#     page's real commands followed by values or a description pass;
#   * a check given nothing to read says how to call it and exits 2.
#
# Usage: tests/docs/commands.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
export BINARY="$BIN"
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/docs/$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
# The binary runs under this run's own home, never the operator's.
export HOME="$ROOT/home" HF_HOME="$ROOT/home/huggingface" XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"
export TMPDIR="$HOME"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
passed() { echo "ok: $1" >>"$REPORT"; }
# check EXPECTED ARGS...: the check over ARGS, its standard error in $err,
# its status required to be EXPECTED.
check() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  err=$(sh tests/docs/named-commands.sh "$@" 2>&1 >/dev/null)
  status=$?
  set -e
  printf '$ tests/docs/named-commands.sh %s\nexit: %s\nstderr: %s\n\n' "$*" "$status" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "the check over $* exited $status, expected $expected: $err"
}

every_command_the_docs_name_exists() {
  check 0 README.md docs
  [ -z "$err" ] || fail "the docs name commands ${OWN_ID} does not have: $err"
  passed every_command_the_docs_name_exists
}

a_command_ster_does_not_have_is_refused() {
  page="$ROOT/pages/guide/nested/page.md"
  mkdir -p "$(dirname "$page")"
  printf '%s\n' '# A page' '' '```sh' \
    ''"${OWN_ID}"' vector train --model example-model --pairs pairs.json   # a real command and its values' \
    ''"${OWN_ID}"' workspace select calm' \
    ''"${OWN_ID}"' vector frobnicate --model example-model' \
    ''"${OWN_ID}"' vector train     learn one vector per selected layer' \
    '```' >"$page"
  check 1 "$ROOT/pages"
  [ "$err" = "$page:6: names \`${OWN_ID} vector frobnicate\`, which ${OWN_ID} does not have: ${OWN_ID} vector frobnicate --help exits 2" ] \
    || fail "the refusal of ${OWN_ID} vector frobnicate is not the whole sentence: $err"
  passed a_command_ster_does_not_have_is_refused
}

a_check_given_nothing_says_how_to_call_it() {
  check 2
  [ "$err" = "usage: tests/docs/named-commands.sh FILE|DIR..." ] || fail "the check given nothing said: $err"
  passed a_check_given_nothing_says_how_to_call_it
}

every_command_the_docs_name_exists
a_command_ster_does_not_have_is_refused
a_check_given_nothing_says_how_to_call_it
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
