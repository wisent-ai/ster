#!/bin/sh
# Real test of how reading, checking and writing a pair-set file fails
# (`<program>.pairs.file` and the `<program>.file` layer it uses), through the built
# binary, on files this run creates under its own directory.
#
# A missing file, one this account may not read, a directory, a path through
# a file, bytes that are not JSON, JSON cut short, JSON that is not a pair
# set, a set whose last pair is removed (the file is kept), a pair with an
# empty side, a set under a file, a set in a read-only directory, a set
# written past the file-size limit and a merge into a directory are each
# refused with their declared sentence and exit status, and the file on disk
# is read after it. A missing file handed to the program's `workspace import` is
# rejected with the same cause in its report. A read-only file system is
# tests/pairs/imports/mounts.sh.
#
# Usage: tests/pairs/imports/file.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/pairs-file/$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"
trap 'chmod -R u+w "$ROOT" 2>/dev/null || true' EXIT

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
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
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }
inspect() { run "$1" pairs inspect --pairs "$2" --dedupe-bits 3 --dedupe-bands 4 --unbalanced-ratio 3; }

[ "$(id -u)" != 0 ] || fail "run as an ordinary account: root ignores the read-only directory one refusal needs"

a_missing_pair_set_is_refused() {
  inspect 1 "$ROOT/absent.json"
  said "reading pair set $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the pair set named; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: "
  said "; fix: name an existing pair-set file (\`ls -ln $ROOT\` shows what that directory holds), or write one with \`$OWN_PROGRAM pairs add --pairs $ROOT/absent.json --positive <text> --negative <text>\`"
  run 1 workspace import "$ROOT/absent.json"
  check "the import is rejected" "$(echo "$out" | jq -r .status)" "rejected"
  check "its report names the cause" "$(echo "$out" | jq -r .cause.id)" "pair-set-missing"
  passed a_missing_pair_set_is_refused
}

a_pair_set_this_account_may_not_read_is_refused() {
  printf '{"trait_name": "calm", "pairs": [{"positive": "Still.", "negative": "Loud."}]}' >"$ROOT/closed.json"
  chmod 000 "$ROOT/closed.json"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  inspect 1 "$ROOT/closed.json"
  chmod 644 "$ROOT/closed.json"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "reading the pair set $ROOT/closed.json: this account may not read it: the file's permission bits or owner keep this account out; observed: path: $ROOT/closed.json (a file, "
  said ", mode 000, owner uid $(id -u)); the system answered: "
  said "; fix: give this account read access to $ROOT/closed.json (\`chmod u+r $ROOT/closed.json\` as its owner), or name a copy it may read"
  passed a_pair_set_this_account_may_not_read_is_refused
}

a_directory_named_as_a_pair_set_is_refused() {
  mkdir -p "$ROOT/directory.json"
  inspect 1 "$ROOT/directory.json"
  said "reading the pair set $ROOT/directory.json: $ROOT/directory.json is a directory, and the pair set is one file; observed: path: $ROOT/directory.json (a directory, "
  said "; fix: name the file that holds the pair set, not a directory; \`ls -ln $ROOT/directory.json\` shows what the directory holds"
  passed a_directory_named_as_a_pair_set_is_refused
}

a_pair_set_below_a_file_is_refused() {
  : >"$ROOT/plain"
  inspect 1 "$ROOT/plain/set.json"
  said "reading the pair set $ROOT/plain/set.json: the path runs through a file: $ROOT/plain is not a directory, so nothing can be found below it; observed: path: $ROOT/plain/set.json; $ROOT/plain: a file, 0 bytes, "
  said "; fix: name the pair set by a path that runs through directories only; $ROOT/plain is a file"
  passed a_pair_set_below_a_file_is_refused
}

a_pair_set_that_is_not_json_is_refused() {
  printf 'nope' >"$ROOT/notjson.json"
  inspect 1 "$ROOT/notjson.json"
  said "reading the pair set $ROOT/notjson.json: it is not JSON, and the pair set is the JSON \`$OWN_PROGRAM pairs add\`, \`$OWN_PROGRAM pairs import\` or \`$OWN_PROGRAM pairs synthesize\` writes, "
  said ": it is another kind of file, or one broken by hand; observed: path: $ROOT/notjson.json (a file, 4 bytes, "
  said "; the JSON reader stopped at line 1, column "
  passed a_pair_set_that_is_not_json_is_refused
}

a_pair_set_cut_short_is_refused() {
  printf '{"trait_name": "calm", "pairs": [' >"$ROOT/cut.json"
  inspect 1 "$ROOT/cut.json"
  said "reading the pair set $ROOT/cut.json: it ends before its JSON value closes: it was cut short while it was written (a full disk, a process stopped midway); observed: path: $ROOT/cut.json (a file, 33 bytes, "
  said "; the JSON reader ran out at line 1, column "
  said "; fix: write the pair set again; it is the JSON \`$OWN_PROGRAM pairs add\`"
  passed a_pair_set_cut_short_is_refused
}

a_file_that_is_not_a_pair_set_is_refused() {
  printf '{"not": "pairs"}' >"$ROOT/other.json"
  inspect 1 "$ROOT/other.json"
  said "reading the pair set $ROOT/other.json: it is JSON of another form than the pair set, which is the JSON \`$OWN_PROGRAM pairs add\`, \`$OWN_PROGRAM pairs import\` or \`$OWN_PROGRAM pairs synthesize\` writes, "
  said ": a field it requires is missing, a field holds another type or value, or it is a document of another kind; observed: path: $ROOT/other.json (a file, 16 bytes, "
  said "; at line 1, column 6 the reader answered: unknown field \`not\`, expected \`trait_name\` or \`pairs\` at line 1 column 6"
  passed a_file_that_is_not_a_pair_set_is_refused
}

removing_the_last_pair_is_refused_and_the_file_kept() {
  run 0 pairs add --pairs "$ROOT/one.json" --positive "Glad to help." --negative "No."
  run 1 pairs remove --pairs "$ROOT/one.json" --index 0
  said "checking pair set $ROOT/one.json: pair set $ROOT/one.json contains no pairs; observed: pairs: 0; trait_name: "
  said "; fix: add a pair with \`$OWN_PROGRAM pairs add --pairs <file> --positive <text> --negative <text>\`"
  check "the file keeps its pair" "$(jq '.pairs | length' "$ROOT/one.json")" "1"
  passed removing_the_last_pair_is_refused_and_the_file_kept
}

a_pair_with_an_empty_side_is_refused() {
  printf '{"trait_name": "calm", "pairs": [{"positive": "Still.", "negative": "Loud."}, {"positive": "Quiet.", "negative": " "}]}' >"$ROOT/blank.json"
  inspect 1 "$ROOT/blank.json"
  said "checking pair set $ROOT/blank.json: pair set $ROOT/blank.json contains an empty positive or negative prompt; observed: pair 1 has an empty negative; fix: write that side with \`$OWN_PROGRAM pairs edit --pairs <file> --index 1 --negative <text>\`, or take the pair out with \`$OWN_PROGRAM pairs remove --pairs <file> --index 1\`"
  passed a_pair_with_an_empty_side_is_refused
}

a_set_under_a_file_is_refused() {
  : >"$ROOT/afile"
  run 1 pairs add --pairs "$ROOT/afile/set.json" --positive "Still." --negative "Loud."
  said "creating the directory of the pair set $ROOT/afile/set.json: the path runs through a file: $ROOT/afile is not a directory, so nothing can be created below it; observed: path: $ROOT/afile/set.json; $ROOT/afile: a file, 0 bytes, "
  said "; nothing was written; the system answered: "
  said "; fix: name a path that runs through directories only, or move $ROOT/afile out of the way"
  check "the file in the way is untouched" "$(wc -c <"$ROOT/afile" | tr -d ' ')" "0"
  passed a_set_under_a_file_is_refused
}

a_set_in_a_read_only_directory_is_refused() {
  mkdir -p "$ROOT/read-only"
  chmod 555 "$ROOT/read-only"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  run 1 pairs add --pairs "$ROOT/read-only/set.json" --positive "Still." --negative "Loud."
  chmod 755 "$ROOT/read-only"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "opening for writing the pair set $ROOT/read-only/set.json: this account may not change $ROOT/read-only or $ROOT/read-only/set.json: their permission bits or owner keep this account out; observed: path: $ROOT/read-only/set.json (absent); directory $ROOT/read-only (a directory, "
  said ", mode 555, owner uid $(id -u)); nothing was written, and a set already there is unchanged; the system answered: "
  said "; fix: give this account write access to $ROOT/read-only (\`chmod u+w $ROOT/read-only\` as its owner), or name a path in a directory it may write"
  [ ! -e "$ROOT/read-only/set.json" ] || fail "a refused write left $ROOT/read-only/set.json"
  passed a_set_in_a_read_only_directory_is_refused
}

# A file-size limit of zero blocks: the set is created, and its first write
# is answered EFBIG. SIGXFSZ is ignored, which an exec keeps, so the write is
# refused rather than the process killed; standard error goes to a pipe,
# which no file-size limit holds.
a_set_larger_than_a_file_may_grow_is_refused() {
  mkdir -p "$ROOT/limited"
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  err=$(isolated sh -c 'trap "" XFSZ; ulimit -f 0; exec "$@"' sh "$BIN" pairs add --pairs "$ROOT/limited/set.json" \
    --positive "Still." --negative "Loud." 2>&1 >/dev/null </dev/null)
  status=$?
  set -e
  printf '$ (ulimit -f 0) '"${OWN_ID}"' pairs add --pairs %s\nexit: %s\nstderr: %s\n\n' "$ROOT/limited/set.json" "$status" "$err" >>"$REPORT"
  check "a write past the file-size limit exits as one retrying can help" "$status" "69"
  said "Error: writing the pair set $ROOT/limited/set.json: the disk holding $ROOT/limited has no room left for $ROOT/limited/set.json, or $ROOT/limited/set.json passes the largest size the file system or this process's file-size limit lets a file reach; observed: path: $ROOT/limited/set.json (a file, 0 bytes, mode " \
    ", owner uid $(id -u)); directory $ROOT/limited; the file was emptied and holds only part of the set; the system answered: File too large (os error 27); fix: free space on the disk holding $ROOT/limited (\`df -h $ROOT/limited\` shows it), or raise this process's file-size limit (\`ulimit -f\` shows it), then run the command again"
  check "the refused set holds nothing" "$(wc -c <"$ROOT/limited/set.json" | tr -d ' ')" "0"
  # The emptied file is no set `pairs add` reads; without it and without the
  # limit the same command writes the set.
  rm "$ROOT/limited/set.json"
  run 0 pairs add --pairs "$ROOT/limited/set.json" --positive "Still." --negative "Loud."
  check "the set written without the limit holds the pair" \
    "$(jq -r '[(.pairs | length), .pairs[0].positive, .pairs[0].negative] | join(" ")' "$ROOT/limited/set.json")" "1 Still. Loud."
  passed a_set_larger_than_a_file_may_grow_is_refused
}

a_merge_into_a_directory_is_refused() {
  printf '{"trait_name": "calm", "pairs": [{"positive": "Still.", "negative": "Loud."}]}' >"$ROOT/calm.json"
  printf '{"trait_name": "kind", "pairs": [{"positive": "Thank you.", "negative": "Go away."}]}' >"$ROOT/kind.json"
  mkdir -p "$ROOT/merged.json"
  run 1 pairs merge --pairs "$ROOT/calm.json" --pairs "$ROOT/kind.json" --trait goodness --output "$ROOT/merged.json"
  said "opening for writing the pair set $ROOT/merged.json: $ROOT/merged.json is a directory, and the pair set is one file; observed: path: $ROOT/merged.json (a directory, "
  said "; fix: name a file path for the pair set, not the directory $ROOT/merged.json"
  [ -z "$(ls -A "$ROOT/merged.json")" ] || fail "a refused merge wrote into $ROOT/merged.json"
  passed a_merge_into_a_directory_is_refused
}

a_missing_pair_set_is_refused
a_pair_set_this_account_may_not_read_is_refused
a_directory_named_as_a_pair_set_is_refused
a_pair_set_below_a_file_is_refused
a_pair_set_that_is_not_json_is_refused
a_pair_set_cut_short_is_refused
a_file_that_is_not_a_pair_set_is_refused
removing_the_last_pair_is_refused_and_the_file_kept
a_pair_with_an_empty_side_is_refused
a_set_under_a_file_is_refused
a_set_in_a_read_only_directory_is_refused
a_set_larger_than_a_file_may_grow_is_refused
a_merge_into_a_directory_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
