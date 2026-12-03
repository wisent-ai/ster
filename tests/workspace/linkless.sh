#!/bin/sh
# Real test of an import whose commit the file system refuses, through the
# built binary: with the workspace on a file system that makes no hard links,
# The program's `workspace import` stages the copy, cannot link it into place, removes
# the staged copy and refuses (exit 1, `<program>.workspace.import`
# link-unsupported) with nothing written; the same import with the workspace
# back on this checkout's file system is imported.
#
# the product's `TEST_LINKLESS_DIR` variable names a directory this account may write on a file
# system whose link(2) answers EOPNOTSUPP, such as a FAT or exFAT volume; this
# run's workspace is made in a directory of its own under it and removed when
# the run passes. Nothing else of the operator's is read or written.
#
# Usage: the product's `TEST_LINKLESS_DIR` variable=<dir> tests/workspace/linkless.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=linkless . "$(dirname "$0")/harness.sh"
LINKLESS_DIR=$(own_value TEST_LINKLESS_DIR)
[ -n "$LINKLESS_DIR" ] \
  || fail "${OWN_PREFIX}TEST_LINKLESS_DIR is required: name a directory this account may write on a file system that makes no hard links (a FAT or exFAT volume), under which this run makes its workspace"
[ -d "$LINKLESS_DIR" ] || fail "${OWN_PREFIX}TEST_LINKLESS_DIR $LINKLESS_DIR is not a directory"
DATA="$(cd "$LINKLESS_DIR" && pwd -P)/${OWN_ID}-linkless-$RUN"
mkdir "$DATA"
echo "linkless data home: $DATA" >>"$REPORT"

a_commit_the_filesystem_refuses_is_rolled_back() {
  fresh
  linkless="$DATA/$OWN_ID"
  PREFIX="env XDG_DATA_HOME=$DATA"
  run_as_pid 1 workspace import "$SRC/calm.json"
  PREFIX=
  said "Error: committing the import of $SRC/calm.json as calm: the file system holding $linkless/pairs does not make hard links, and an import is committed by linking its staged copy into place so no reader sees half of it; observed: $linkless/pairs/calm.json: not created; $linkless/pairs/.calm.$pid.incoming was removed; the system answered: "
  said "; fix: keep the workspace on a file system that makes hard links (point XDG_DATA_HOME at one), then import again"
  [ ! -e "$linkless/pairs/calm.json" ] || fail "the refused import left $linkless/pairs/calm.json"
  [ ! -e "$linkless/pairs/.calm.$pid.incoming" ] || fail "the refused import left its staging file"
  [ ! -e "$linkless/workspace.json" ] || fail "the refused import wrote $linkless/workspace.json"
  run 0 workspace import "$SRC/calm.json"
  check "the import on this checkout's file system is imported" "$(echo "$out" | jq -r .status)" "imported"
  check "the workspace holds calm" "$(jq -r '.pair_sets[].id' "$WS/workspace.json")" "calm"
  check "the copy holds its pairs" "$(jq '.pairs | length' "$WS/pairs/calm.json")" "8"
  passed a_commit_the_filesystem_refuses_is_rolled_back
}

a_commit_the_filesystem_refuses_is_rolled_back

rm -rf "$DATA"
touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
