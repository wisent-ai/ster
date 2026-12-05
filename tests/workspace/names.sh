#!/bin/sh
# Real test of importing a pair set whose file name is not UTF-8, through the
# built binary, in a workspace this run creates under its own directory: no
# id is derived from it (exit 2, `<program>.workspace.import` name-not-utf8), the
# report names the cause and nothing is written; the same file named with
# --name is imported.
#
# The file is made with a name holding the byte 0xff, in a directory of this
# run under STER_TEST_NON_UTF8_DIR, which names a directory this account may
# write on a file system that keeps a file name's bytes as given (ext4, tmpfs;
# APFS refuses such a name with EILSEQ); it is removed when the run passes.
#
# Usage: STER_TEST_NON_UTF8_DIR=<dir> tests/workspace/names.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=names . "$(dirname "$0")/harness.sh"
[ -n "${STER_TEST_NON_UTF8_DIR:-}" ] \
  || fail "STER_TEST_NON_UTF8_DIR is required: name a directory this account may write on a file system that keeps a file name's bytes as given (ext4 or tmpfs; APFS refuses a name that is not UTF-8), under which this run makes the file it imports"
[ -d "$STER_TEST_NON_UTF8_DIR" ] || fail "STER_TEST_NON_UTF8_DIR $STER_TEST_NON_UTF8_DIR is not a directory"
NAMES="$(cd "$STER_TEST_NON_UTF8_DIR" && pwd -P)/${OWN_ID}-names-$RUN"
mkdir "$NAMES"
echo "non-UTF-8 directory: $NAMES" >>"$REPORT"

a_file_name_that_is_not_utf8_needs_a_name() {
  fresh
  name="$NAMES/$(printf 'calm\377').json"
  cp "$SRC/calm.json" "$name" 2>"$ROOT/cp-stderr" \
    || fail "STER_TEST_NON_UTF8_DIR $STER_TEST_NON_UTF8_DIR is on a file system that refuses a file name that is not UTF-8 ($(cat "$ROOT/cp-stderr")); name a directory on ext4 or tmpfs"
  # The product shows the name with its byte that is not UTF-8 replaced by U+FFFD.
  shown="$NAMES/calm$(printf '\357\277\275').json"
  run 2 workspace import "$name"
  said "Error: deriving a pair-set id from $shown: $shown has a file name that is not UTF-8, and a pair-set id is text; observed: file name, its bytes that are not UTF-8 replaced: calm$(printf '\357\277\275').json; fix: name the set with --name, or rename the file to a UTF-8 name"
  check "the report says rejected" "$(echo "$out" | jq -r .status)" "rejected"
  check "the report names the cause" "$(echo "$out" | jq -r .cause.id)" "name-not-utf8"
  check "the report counts the pairs it read" "$(echo "$out" | jq -r .pair_count)" "8"
  [ ! -e "$WS/workspace.json" ] || fail "a rejected import wrote $WS/workspace.json"
  [ ! -e "$WS/pairs" ] || fail "a rejected import made $WS/pairs"
  run 0 workspace import "$name" --name calm
  check "the named import is imported" "$(echo "$out" | jq -r .status)" "imported"
  check "the workspace holds it as calm" "$(jq -r '.pair_sets[].id' "$WS/workspace.json")" "calm"
  check "calm is active" "$(jq -r .active_pair_set "$WS/workspace.json")" "calm"
  check "the copy holds its pairs" "$(jq '.pairs | length' "$WS/pairs/calm.json")" "8"
  passed a_file_name_that_is_not_utf8_needs_a_name
}

a_file_name_that_is_not_utf8_needs_a_name
rm -rf "$NAMES"

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
