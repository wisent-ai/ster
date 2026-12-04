#!/bin/sh
# Real test of how the program's `model fixture create` fails at the limits of the
# host it runs on (`<program>.model.fixture`, docs/guide/models/fixtures.md):
# a feed-forward wider than this host can count, and a file the system
# refuses to write once the output directory exists. The inputs are copies
# of the example declaration, config and tokenizer declaration under the
# run's own HOME, changed in one place with jq; the second runs under the
# shell's own file-size limit (`ulimit -f`), with SIGXFSZ ignored so the
# write is refused instead of the process stopped. Each refusal is its whole
# declared sentence, the system's words its hole, and no output is left behind.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/fixture_limits.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/fixture-limits-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh).
. tests/support/isolated.sh

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# create EXPECTED DECLARATION OUTPUT: run the command; $err is its stderr.
create() {
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  isolated "$BIN" model fixture create --from "$2" --output "$3" >"$ROOT/stdout" 2>"$ROOT/stderr" </dev/null
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' model fixture create --from %s --output %s\nexit: %s\nstderr: %s\n\n' "$2" "$3" "$status" "$err" >>"$REPORT"
  [ "$status" -eq "$1" ] || fail "exited $status, expected $1: $err"
}
# said PART...: the last command's standard error is the whole refusal: the one PART, or
# the PARTs with the system's words between them (holed, tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the system's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# inputs NAME [DECLARATION-JQ [CONFIG-JQ]]: a copy of the example inputs at
# $ROOT/NAME, changed by the jq programs; $FROM is its declaration.
inputs() {
  DIR="$ROOT/$1"
  mkdir -p "$DIR"
  cp docs/examples/model/vocabulary.json "$DIR/"
  jq "${2:-.}" docs/examples/model/fixture.json >"$DIR/fixture.json"
  jq "${3:-.}" docs/examples/model/config.json >"$DIR/config.json"
  FROM="$DIR/fixture.json"
}

inputs base
# Setup: the example declaration writes a checkpoint the program loads.
create 0 "$FROM" "$ROOT/base/out"
passed "the example declaration writes a checkpoint ${OWN_NAME} loads"

# 2^62 feed-forward rows of 64 values each are 2^68 values, past the 2^64
# this host's sizes count; the first layer's gate projection is the first
# tensor that wide.
a_tensor_past_the_host_is_refused() {
  inputs wide-feed-forward '.' '.intermediate_size = 4611686018427387904'
  create 1 "$FROM" "$DIR/out"
  said "Error: building fixture tensor model.layers.0.mlp.gate_proj.weight of shape [4611686018427387904, 64]: this host cannot hold its 4611686018427387904 × 64, past 18446744073709551615 values: the declared widths ask for more memory than it has, or for more values than it can count; observed: model.layers.0.mlp.gate_proj.weight: shape [4611686018427387904, 64], 4611686018427387904 × 64, past 18446744073709551615 values; the allocator answered: the count overflows this host's sizes; fix: lower hidden_size, intermediate_size, vocab_size or the head counts in the config; a fixture is meant to be small"
  [ ! -e "$DIR/out" ] || fail "a refused fixture left $DIR/out"
  passed a_tensor_past_the_host_is_refused
}

# `ulimit -f 1` caps every file the command writes at one block, 512 bytes
# (1024 where the shell counts kilobytes); the config, the first file
# written into the new output, is longer. Stdout goes to /dev/null and
# stderr to a pipe, which the cap does not reach.
a_write_the_disk_refuses_is_refused() {
  inputs capped
  bytes=$(wc -c <"$DIR/config.json" | tr -d ' ')
  [ "$bytes" -gt 1024 ] || fail "the config is $bytes bytes, within the cap"
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  err=$( (trap '' XFSZ; ulimit -f 1; isolated_exec "$BIN" model fixture create --from "$FROM" --output "$DIR/out" 2>&1 >/dev/null </dev/null) )
  status=$?
  set -e
  printf '$ ulimit -f 1; '"${OWN_ID}"' model fixture create --from %s --output %s\nexit: %s\nstderr: %s\n\n' "$FROM" "$DIR/out" "$status" "$err" >>"$REPORT"
  [ "$status" -eq 1 ] || fail "exited $status, expected 1: $err"
  said "Error: writing fixture config $DIR/out/config.json: the disk refused the write after the output directory was created: it is full or read-only, the file passes this process's file-size limit, or the directory was removed meanwhile; observed: $bytes bytes to write; error kind FileTooLarge; the system answered: " \
    "; the output $DIR/out this run created was removed; fix: free space on the disk holding $DIR/out/config.json, raise this process's file-size limit (\`ulimit -f\` shows it), or choose an output on another disk, and run the command again"
  [ ! -e "$DIR/out" ] || fail "a refused fixture left $DIR/out"
  passed a_write_the_disk_refuses_is_refused
}

a_tensor_past_the_host_is_refused
a_write_the_disk_refuses_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
