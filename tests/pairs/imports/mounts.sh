#!/bin/sh
# Real test of a pair set written onto a file system mounted read-only,
# through the built binary: `ster pairs add` is refused (exit 1,
# `ster.file` file-system-read-only) with nothing written, and the same set
# named on this checkout's file system is written.
#
# STER_TEST_READ_ONLY_DIR names a directory on a file system mounted
# read-only (on macOS, `/` is the sealed system volume; elsewhere a volume
# `mount` lists as ro). Nothing is written there: the refusal is the
# system's answer to creating the file.
#
# Usage: STER_TEST_READ_ONLY_DIR=<dir> tests/pairs/imports/mounts.sh   (STER selects the binary, default .build/kompilator/debug/ster)
set -eu
cd "$(dirname "$0")/../../.."
BIN=${STER:-.build/kompilator/debug/ster}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/pairs-mounts/$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
export HOME="$ROOT/home" XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"
mkdir -p "$HOME"
export TMPDIR="$HOME"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1
}
run() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$("$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(cat "$ROOT/stderr")
  printf '$ ster %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "ster $* exited $status, expected $expected: $err"
}
said() {
  case "$err" in
    *"$1"*) ;;
    *) fail "expected '$1' in the refusal, got: $err" ;;
  esac
}
passed() { echo "ok: $1" >>"$REPORT"; }

[ -n "${STER_TEST_READ_ONLY_DIR:-}" ] \
  || fail "STER_TEST_READ_ONLY_DIR is required: name a directory on a file system mounted read-only (on macOS, /)"
[ -d "$STER_TEST_READ_ONLY_DIR" ] || fail "STER_TEST_READ_ONLY_DIR $STER_TEST_READ_ONLY_DIR is not a directory"
READ_ONLY=$(cd "$STER_TEST_READ_ONLY_DIR" && pwd -P)
echo "read-only directory: $READ_ONLY" >>"$REPORT"

a_set_on_a_read_only_file_system_is_refused() {
  target="${READ_ONLY%/}/ster-pairs-$RUN.json"
  directory=$(dirname "$target")
  run 1 pairs add --pairs "$target" --positive "Still." --negative "Loud."
  said "Error: opening for writing the pair set $target: the file system holding $directory is mounted read-only, so nothing on it can change; observed: path: $target; directory $directory (a directory, "
  said "); nothing was written, and a set already there is unchanged; the system answered: Read-only file system (os error 30); fix: name a path on a file system mounted for writing (\`mount\` lists which are read-only)"
  [ ! -e "$target" ] || fail "a refused write left $target"
  run 0 pairs add --pairs "$ROOT/set.json" --positive "Still." --negative "Loud."
  [ "$(jq '.pairs | length' "$ROOT/set.json")" = 1 ] || fail "the set written on this checkout's file system does not hold its pair"
  passed a_set_on_a_read_only_file_system_is_refused
}

a_set_on_a_read_only_file_system_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
