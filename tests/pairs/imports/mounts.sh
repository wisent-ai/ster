#!/bin/sh
# Real test of a pair set written onto a file system mounted read-only,
# through the built binary: the program's `pairs add` is refused (exit 1,
# `<program>.file` file-system-read-only) with nothing written, and the same set
# named on this checkout's file system is written.
#
# the product's `TEST_READ_ONLY_DIR` variable names a directory on a file system mounted
# read-only (on macOS, `/` is the sealed system volume; elsewhere a volume
# `mount` lists as ro). Nothing is written there: the refusal is the
# system's answer to creating the file.
#
# Usage: the product's `TEST_READ_ONLY_DIR` variable=<dir> tests/pairs/imports/mounts.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/pairs-mounts/$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"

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
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }

READ_ONLY_DIR=$(own_value TEST_READ_ONLY_DIR)
[ -n "$READ_ONLY_DIR" ] \
  || fail "${OWN_PREFIX}TEST_READ_ONLY_DIR is required: name a directory on a file system mounted read-only (on macOS, /)"
[ -d "$READ_ONLY_DIR" ] || fail "${OWN_PREFIX}TEST_READ_ONLY_DIR $READ_ONLY_DIR is not a directory"
READ_ONLY=$(cd "$READ_ONLY_DIR" && pwd -P)
echo "read-only directory: $READ_ONLY" >>"$REPORT"

a_set_on_a_read_only_file_system_is_refused() {
  target="${READ_ONLY%/}/${OWN_ID}-pairs-$RUN.json"
  directory=$(dirname "$target")
  run 1 pairs add --pairs "$target" --positive "Still." --negative "Loud."
  said "Error: opening for writing the pair set $target: the file system holding $directory is mounted read-only, so nothing on it can change; observed: path: $target; directory $directory (a directory, " \
    "); nothing was written, and a set already there is unchanged; the system answered: Read-only file system (os error 30); fix: name a path on a file system mounted for writing (\`mount\` lists which are read-only)"
  [ ! -e "$target" ] || fail "a refused write left $target"
  run 0 pairs add --pairs "$ROOT/set.json" --positive "Still." --negative "Loud."
  [ "$(jq '.pairs | length' "$ROOT/set.json")" = 1 ] || fail "the set written on this checkout's file system does not hold its pair"
  passed a_set_on_a_read_only_file_system_is_refused
}

a_set_on_a_read_only_file_system_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
