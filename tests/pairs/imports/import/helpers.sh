# Sourced by tests/pairs/imports/import.sh: each command run with its exit
# status, stdout and stderr in the report, and the checks of what it said.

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
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# One refused import: status, then the rest of its arguments; no set may be written.
refused() {
  run "$@" --seed 7 --output "$OUT"
  [ ! -e "$OUT" ] || fail "a refused import wrote $OUT"
}
# The step every row-flag refusal names: the command that read the flags.
flags() { printf 'reading the row flags of `%s pairs import --benchmark %s`' "$OWN_PROGRAM" "$1"; }
