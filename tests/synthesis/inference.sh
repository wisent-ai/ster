#!/bin/sh
# Real test of the refusals of `<program>.inference`, the layer every hosted
# completion goes through (the authority's `capabilities call inference --consumer
# <program> --json`), that local state provokes, through the built binary:
#
#   * a blank route, refused (exit 2) before the authority is asked, by
#     `<program> pairs synthesize --generator the gateway` and `<program> decisions synthesize`;
#   * no `the authority` at any place the authority says another program finds it (the authority's `BIN` variable,
#     else PATH, else ${the authority's `BIN_DIR` variable:-$HOME/the authority's bin directory}/stado), refused
#     (exit 1) naming the call it could not start and every place it looked;
#   * those places looked at in that order, an empty variable counting as
#     unset, shown by which `the authority` a refusal names;
#   * an authority's `BIN` variable naming nothing, a `the authority` this account may not execute
#     and a `the authority` whose interpreter is missing, each refused (exit 1).
#
# The files put where the authority's program would be are never run: each is
# refused by the system before anything in it executes.
#
# Nothing is written, and no model is fetched. Nothing answering is
# tests/synthesis/resolved.sh, which needs a real it.
#
# Usage: tests/synthesis/inference.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/synthesis/inference-$RUN"
mkdir -p "$ROOT/home" "$ROOT/empty"
REPORT="$ROOT/report.txt"
OUT="$ROOT/set.json"
export HOME="$ROOT/home" XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"
mkdir -p "$HOME"
export TMPDIR="$HOME"
unset "${AUTHORITY_PREFIX}BIN" "${AUTHORITY_PREFIX}BIN_DIR"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
run() {
  expected=$1
  shift
  set +e
  out=$("$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  # grep exits 1 when every line was a wait line; any other failure stops the run.
  err=$(grep -v '^czekam\|^koniec czekania' "$ROOT/stderr" || [ $? -eq 1 ])  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/grep.html
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
  [ ! -e "$OUT" ] || fail "a refused run wrote $OUT"
}
said() {
  case "$err" in
    *"$1"*) ;;
    *) fail "expected '$1' in the refusal, got: $err" ;;
  esac
}
passed() { echo "ok: $1" >>"$REPORT"; }
SYNTH="pairs synthesize --generator ${GATEWAY_ID} --trait calm --count 1 --retry-multiplier 2 --dedupe-bits 3 --dedupe-bands 8 --max-new-tokens 16 --temperature 0.7 --top-p 0.9 --seed 1 --opposite tense --output $OUT"

a_blank_route_is_refused() {
  # shellcheck disable=SC2086
  run 2 $SYNTH --generator-model " "
  said "Error: choosing the route $OWN_NAME asks ${AUTHORITY_NAME}'s inference alternatives for: the route is blank; observed: --generator-model \" \"; fix: name a ${GATEWAY_NAME} alias"
  run 2 decisions synthesize --schema "$ROOT/no-such-schema.json" --generator-model "" --per-option 1 \
    --retry-multiplier 2 --temperature 0.7 --max-tokens 16 --output "$OUT"
  said "the route is blank; observed: --generator-model \"\";"
  passed a_blank_route_is_refused
}

# Run the synthesis with the environment assignments given first, under
# this run's HOME, and keep its exit status and standard error.
synthesize() {
  set +e
  # shellcheck disable=SC2086
  out=$(env "$@" "$BIN" $SYNTH --generator-model wisent-backend/chat/primary 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(cat "$ROOT/stderr")
  printf '$ %s '"${OWN_ID}"' %s\nexit: %s\nstderr: %s\n\n' "$*" "$SYNTH" "$status" "$err" >>"$REPORT"
  [ "$status" -eq 1 ] || fail "${OWN_ID} with $* exited $status, expected 1: $err"
  [ ! -e "$OUT" ] || fail "a refused run wrote $OUT"
}

# A file named the authority at `$1` that this account may not execute: whatever
# finds it is refused naming it, so the refusal shows which place won.
closed() {
  mkdir -p "$(dirname "$1")"
  : >"$1"
  chmod 644 "$1"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
}

a_missing_stado_is_refused() {
  synthesize PATH="$ROOT/empty"
  said "Error: starting \`${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: no \`${AUTHORITY_PROGRAM}\` is at any place ${AUTHORITY_NAME} says another program finds it (\`${AUTHORITY_PROGRAM} --help\`)"
  said "; observed: ${AUTHORITY_PREFIX}BIN: unset; PATH: $ROOT/empty; $ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM} (from \$HOME/${AUTHORITY_STATE_DIRECTORY}/bin): absent; fix: install ${AUTHORITY_NAME} with its the installer"
  said "or set ${AUTHORITY_PREFIX}BIN to the path of \`${AUTHORITY_PROGRAM}\`"
  # the authority's `BIN_DIR` variable, when set, takes the place of $HOME/the authority's bin directory.
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/empty"
  said "; observed: ${AUTHORITY_PREFIX}BIN: unset; PATH: $ROOT/empty; $ROOT/empty/${AUTHORITY_PROGRAM} (from ${AUTHORITY_PREFIX}BIN_DIR): absent; fix: "
  # An empty the authority's `BIN` variable or the authority's `BIN_DIR` variable counts as unset.
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN=" "${AUTHORITY_PREFIX}BIN_DIR="
  said "; observed: ${AUTHORITY_PREFIX}BIN: empty, which counts as unset; PATH: $ROOT/empty; $ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM} (from \$HOME/${AUTHORITY_STATE_DIRECTORY}/bin): absent; fix: "
  passed a_missing_stado_is_refused
}

a_stado_bin_naming_nothing_is_refused() {
  closed "$ROOT/order/path/${AUTHORITY_PROGRAM}"
  synthesize "${AUTHORITY_PREFIX}BIN=$ROOT/no-such-authority" PATH="$ROOT/order/path"
  said "Error: starting \`${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: ${AUTHORITY_PREFIX}BIN names $ROOT/no-such-authority, where no file is, and ${AUTHORITY_PREFIX}BIN is the first place ${AUTHORITY_NAME} says another program finds it"
  said "; observed: ${AUTHORITY_PREFIX}BIN: $ROOT/no-such-authority (absent); fix: set ${AUTHORITY_PREFIX}BIN to the path of the \`${AUTHORITY_PROGRAM}\` program"
  synthesize "${AUTHORITY_PREFIX}BIN=$ROOT/empty" PATH="$ROOT/order/path"
  said "observed: ${AUTHORITY_PREFIX}BIN: $ROOT/empty (a directory, "
  passed a_stado_bin_naming_nothing_is_refused
}

# the authority's `BIN` variable before PATH, PATH before ${the authority's `BIN_DIR` variable:-$HOME/the authority's bin directory}.
stado_is_looked_for_in_stados_order() {
  closed "$ROOT/order/named/${AUTHORITY_PROGRAM}"
  closed "$ROOT/order/path/${AUTHORITY_PROGRAM}"
  closed "$ROOT/order/dir/${AUTHORITY_PROGRAM}"
  closed "$ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM}"
  synthesize "${AUTHORITY_PREFIX}BIN=$ROOT/order/named/${AUTHORITY_PROGRAM}" PATH="$ROOT/order/path" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/order/dir"
  said "the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through ${AUTHORITY_PREFIX}BIN may not be executed by this account; observed: $ROOT/order/named/${AUTHORITY_PROGRAM} (a file, "
  synthesize PATH="$ROOT/order/path" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/order/dir"
  said "the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through PATH may not be executed by this account; observed: $ROOT/order/path/${AUTHORITY_PROGRAM} (a file, "
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/order/dir"
  said "the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through ${AUTHORITY_PREFIX}BIN_DIR may not be executed by this account; observed: $ROOT/order/dir/${AUTHORITY_PROGRAM} (a file, "
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN_DIR="
  said "the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through \$HOME/${AUTHORITY_STATE_DIRECTORY}/bin may not be executed by this account; observed: $ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM} (a file, "
  rm "$ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM}"
  passed stado_is_looked_for_in_stados_order
}

# A script whose interpreter does not exist: the system answers "not found"
# for a file that is there.
a_stado_whose_interpreter_is_missing_is_refused() {
  mkdir -p "$ROOT/script-path"
  printf '#!%s/no-such-interpreter\n' "$ROOT" >"$ROOT/script-path/$AUTHORITY_PROGRAM"
  chmod 755 "$ROOT/script-path/${AUTHORITY_PROGRAM}"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  synthesize PATH="$ROOT/script-path"
  said "Error: starting \`$ROOT/script-path/${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: the system answered that the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through PATH does not exist when $OWN_NAME started it"
  said "; observed: $ROOT/script-path/${AUTHORITY_PROGRAM} (a file, "
  said "its interpreter: #!$ROOT/no-such-interpreter; the system's error kind: NotFound; it answered: "
  passed a_stado_whose_interpreter_is_missing_is_refused
}

# A file named the authority on PATH that this account may not execute.
a_stado_this_account_may_not_execute_is_refused() {
  closed "$ROOT/closed-path/${AUTHORITY_PROGRAM}"
  synthesize PATH="$ROOT/closed-path"
  said "Error: starting \`$ROOT/closed-path/${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through PATH may not be executed by this account"
  said "observed: $ROOT/closed-path/${AUTHORITY_PROGRAM} (a file, "
  said ", mode 644, owner uid $(id -u)); the system's error kind: PermissionDenied; it answered: "
  said "fix: make $ROOT/closed-path/${AUTHORITY_PROGRAM} executable for this account (\`chmod u+x $ROOT/closed-path/${AUTHORITY_PROGRAM}\` as its owner), or set ${AUTHORITY_PREFIX}BIN to the path of an executable \`${AUTHORITY_PROGRAM}\`"
  passed a_stado_this_account_may_not_execute_is_refused
}

a_blank_route_is_refused
a_missing_stado_is_refused
a_stado_bin_naming_nothing_is_refused
stado_is_looked_for_in_stados_order
a_stado_whose_interpreter_is_missing_is_refused
a_stado_this_account_may_not_execute_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
