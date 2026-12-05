# shellcheck shell=sh
# What every real test under tests/workspace/ shares: the binary, the run's
# own directory, home, data and state under target/real-tests/workspace/,
# the report each command, its exit status and its output are written to, and
# the pair sets the imports read ($SRC/calm.json, docs/examples/pairs.json;
# $SRC/other.json, its first two pairs).
#
# A test names its area and sources this file:
#   AREA=names . "$(dirname "$0")/harness.sh"
# AREA may be empty. BINARY selects the binary, default
# .build/kompilator/debug/<program>.
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/workspace/${AREA:+$AREA-}$RUN"
mkdir -p "$ROOT/source"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
SRC="$ROOT/source"
WS="$ROOT/data/$OWN_ID"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"
trap 'chmod -R u+w "$ROOT" 2>/dev/null || true' EXIT

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# run STATUS ARGS...: run the program with ARGS (after $PREFIX, and reading $STDIN,
# when set), record it, and require exit STATUS.
run() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(isolated ${PREFIX:-} "$BIN" "$@" 2>"$ROOT/stderr" <"${STDIN:-/dev/null}")
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# run_as_pid STATUS ARGS...: run the program with ARGS (after $PREFIX, when set) as
# the process whose id is then in $pid (a shell writes its own id, runs
# $BEFORE when set, in which $$ is that id, and hands the id to the program by exec),
# for a refusal that names a staging file the process id names; record it and
# require exit STATUS.
run_as_pid() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  isolated ${PREFIX:-} sh -c 'echo $$ >"$1"; eval "$2"; shift 2; exec "$@"' sh "$ROOT/pid" "${BEFORE:-:}" "$BIN" "$@" \
    >"$ROOT/stdout" 2>"$ROOT/stderr" </dev/null
  status=$?
  set -e
  pid=$(cat "$ROOT/pid")
  out=$(cat "$ROOT/stdout")
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s (process %s)\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$pid" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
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
fresh() {
  chmod -R u+w "$ROOT/data" 2>/dev/null || true
  rm -rf "$ROOT/data" "$ROOT/state" "$ROOT/home"
  mkdir -p "$ROOT/home"
}
passed() { echo "ok: $1" >>"$REPORT"; }

[ "$(id -u)" != 0 ] || fail "run as an ordinary account: root ignores the read-only directories these refusals need"
cp docs/examples/pairs.json "$SRC/calm.json"
jq '.pairs |= .[0:2]' "$SRC/calm.json" >"$SRC/other.json"
