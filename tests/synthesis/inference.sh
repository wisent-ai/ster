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
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"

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
  [ ! -e "$OUT" ] || fail "a refused run wrote $OUT"
}
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
SYNTH="pairs synthesize --generator ${GATEWAY_ID} --trait calm --count 1 --retry-multiplier 2 --dedupe-bits 3 --dedupe-bands 8 --max-new-tokens 16 --temperature 0.7 --top-p 0.9 --seed 1 --opposite tense --output $OUT"
# The authority's places, as the product's refusals name them: the variable, its
# directory variable and the bin directory under HOME.
NAMED="${AUTHORITY_PREFIX}BIN"
DIRECTORY="${AUTHORITY_PREFIX}BIN_DIR"
HOME_BIN="\$HOME/${AUTHORITY_STATE_DIRECTORY}/bin"
STARTING="Error: starting \`${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`"
MISSING="no \`${AUTHORITY_PROGRAM}\` is at any place ${AUTHORITY_NAME} says another program finds it (\`${AUTHORITY_PROGRAM} --help\`): $NAMED is unset, no \`${AUTHORITY_PROGRAM}\` is on PATH and none is at \$$DIRECTORY/${AUTHORITY_PROGRAM} (or $HOME_BIN/${AUTHORITY_PROGRAM} when $DIRECTORY is unset or empty), and ${AUTHORITY_NAME} hands every completion $OWN_NAME asks to its inference alternatives"
MISSING_FIX="install ${AUTHORITY_NAME} with its install-${AUTHORITY_PROGRAM}.sh, which puts it in \$$DIRECTORY when that names a directory, else in $HOME_BIN, or set $NAMED to the path of \`${AUTHORITY_PROGRAM}\`; \`${AUTHORITY_PROGRAM} capabilities call --help\` answers once it is found"
BIN_FIX="set $NAMED to the path of the \`${AUTHORITY_PROGRAM}\` program (\`command -v ${AUTHORITY_PROGRAM}\` prints it when one is on PATH), or unset it so PATH and then \$$DIRECTORY/${AUTHORITY_PROGRAM} (or $HOME_BIN/${AUTHORITY_PROGRAM} when $DIRECTORY is unset or empty) are looked at"

a_blank_route_is_refused() {
  # shellcheck disable=SC2086
  run 2 $SYNTH --generator-model " "
  said "Error: choosing the route $OWN_NAME asks ${AUTHORITY_NAME}'s inference alternatives for: the route is blank; observed: --generator-model \" \"; fix: name a ${GATEWAY_NAME} alias"
  run 2 decisions synthesize --schema "$ROOT/no-such-schema.json" --generator-model "" --per-option 1 \
    --retry-multiplier 2 --temperature 0.7 --max-tokens 16 --output "$OUT"
  said "Error: choosing the route $OWN_NAME asks ${AUTHORITY_NAME}'s inference alternatives for: the route is blank; observed: --generator-model \"\"; fix: name a ${GATEWAY_NAME} alias"
  passed a_blank_route_is_refused
}

# Run the synthesis with the environment assignments given first, under
# this run's HOME, and keep its exit status and standard error.
synthesize() {
  set +e
  # shellcheck disable=SC2086
  out=$(isolated "$@" "$BIN" $SYNTH --generator-model wisent-backend/chat/primary 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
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
  said "$STARTING: $MISSING; observed: $NAMED: unset; PATH: $ROOT/empty; $ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM} (from $HOME_BIN): absent; fix: $MISSING_FIX"
  # the authority's `BIN_DIR` variable, when set, takes the place of $HOME/the authority's bin directory.
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/empty"
  said "$STARTING: $MISSING; observed: $NAMED: unset; PATH: $ROOT/empty; $ROOT/empty/${AUTHORITY_PROGRAM} (from $DIRECTORY): absent; fix: $MISSING_FIX"
  # An empty the authority's `BIN` variable or the authority's `BIN_DIR` variable counts as unset.
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN=" "${AUTHORITY_PREFIX}BIN_DIR="
  said "$STARTING: $MISSING; observed: $NAMED: empty, which counts as unset; PATH: $ROOT/empty; $ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM} (from $HOME_BIN): absent; fix: $MISSING_FIX"
  passed a_missing_stado_is_refused
}

a_stado_bin_naming_nothing_is_refused() {
  closed "$ROOT/order/path/${AUTHORITY_PROGRAM}"
  synthesize "${AUTHORITY_PREFIX}BIN=$ROOT/no-such-authority" PATH="$ROOT/order/path"
  said "Error: starting \`${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: ${AUTHORITY_PREFIX}BIN names $ROOT/no-such-authority, where no file is, and ${AUTHORITY_PREFIX}BIN is the first place ${AUTHORITY_NAME} says another program finds it (\`${AUTHORITY_PROGRAM} --help\`), so PATH and \$HOME/${AUTHORITY_STATE_DIRECTORY}/bin are not looked at; observed: ${AUTHORITY_PREFIX}BIN: $ROOT/no-such-authority (absent); fix: $BIN_FIX"
  synthesize "${AUTHORITY_PREFIX}BIN=$ROOT/empty" PATH="$ROOT/order/path"
  # The hole is the directory's size and permission bits, the system's.
  said "Error: starting \`${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: ${AUTHORITY_PREFIX}BIN names $ROOT/empty, where no file is, and ${AUTHORITY_PREFIX}BIN is the first place ${AUTHORITY_NAME} says another program finds it (\`${AUTHORITY_PROGRAM} --help\`), so PATH and \$HOME/${AUTHORITY_STATE_DIRECTORY}/bin are not looked at; observed: ${AUTHORITY_PREFIX}BIN: $ROOT/empty (a directory, " \
    "); fix: $BIN_FIX"
  passed a_stado_bin_naming_nothing_is_refused
}

# unexecutable PATH THROUGH: the whole refusal of the closed file PATH, found
# through THROUGH; the hole is the system's words for the refused start.
unexecutable() {
  said "Error: starting \`$1 capabilities call inference --consumer $OWN_ID --json\`: the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through $2 may not be executed by this account: its permission bits or a directory before it keep this account out; observed: $1 (a file, 0 bytes, mode 644, owner uid $(id -u)); the system's error kind: PermissionDenied; it answered: " \
    "; fix: make $1 executable for this account (\`chmod u+x $1\` as its owner), or set $NAMED to the path of an executable \`${AUTHORITY_PROGRAM}\`"
}

# the authority's `BIN` variable before PATH, PATH before ${the authority's `BIN_DIR` variable:-$HOME/the authority's bin directory}.
stado_is_looked_for_in_stados_order() {
  closed "$ROOT/order/named/${AUTHORITY_PROGRAM}"
  closed "$ROOT/order/path/${AUTHORITY_PROGRAM}"
  closed "$ROOT/order/dir/${AUTHORITY_PROGRAM}"
  closed "$ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM}"
  synthesize "${AUTHORITY_PREFIX}BIN=$ROOT/order/named/${AUTHORITY_PROGRAM}" PATH="$ROOT/order/path" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/order/dir"
  unexecutable "$ROOT/order/named/${AUTHORITY_PROGRAM}" "$NAMED"
  synthesize PATH="$ROOT/order/path" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/order/dir"
  unexecutable "$ROOT/order/path/${AUTHORITY_PROGRAM}" PATH
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN_DIR=$ROOT/order/dir"
  unexecutable "$ROOT/order/dir/${AUTHORITY_PROGRAM}" "$DIRECTORY"
  synthesize PATH="$ROOT/empty" "${AUTHORITY_PREFIX}BIN_DIR="
  unexecutable "$ROOT/home/${AUTHORITY_STATE_DIRECTORY}/bin/${AUTHORITY_PROGRAM}" "$HOME_BIN"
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
  # The holes are the file's size and permission bits and the system's words.
  said "Error: starting \`$ROOT/script-path/${AUTHORITY_PROGRAM} capabilities call inference --consumer $OWN_ID --json\`: the system answered that the \`${AUTHORITY_PROGRAM}\` $OWN_NAME found through PATH does not exist when $OWN_NAME started it: it is a script whose interpreter is not installed, or it was removed after it was found; observed: $ROOT/script-path/${AUTHORITY_PROGRAM} (a file, " \
    "); its interpreter: #!$ROOT/no-such-interpreter; the system's error kind: NotFound; it answered: " \
    "; fix: reinstall ${AUTHORITY_NAME} with its install-${AUTHORITY_PROGRAM}.sh, which writes the program itself rather than a script, or set $NAMED to the path of a \`${AUTHORITY_PROGRAM}\` that starts (\`$ROOT/script-path/${AUTHORITY_PROGRAM} --help\` shows whether it does)"
  passed a_stado_whose_interpreter_is_missing_is_refused
}

# A file named the authority on PATH that this account may not execute.
a_stado_this_account_may_not_execute_is_refused() {
  closed "$ROOT/closed-path/${AUTHORITY_PROGRAM}"
  synthesize PATH="$ROOT/closed-path"
  unexecutable "$ROOT/closed-path/${AUTHORITY_PROGRAM}" PATH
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
