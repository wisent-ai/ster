#!/bin/sh
# Real test of `<program> errors`, the failure catalogue every functionality
# declares in src/failures, through the built binary and its request.
#
#   * errors list answers every functionality, and every cause names its
#     code, exit status, test and documentation anchor;
#   * every area page under docs/guide/errors/ a functionality names is,
#     below its generated-section marker, byte for byte what
#     errors list --markdown --page prints for it;
#   * errors show answers one functionality with every cause it meets
#     through the functionalities it uses;
#   * errors check --repository . with tests/errors/uncatalogued.json and
#     tests/errors/untested.json passes on this checkout;
#   * the causes of <program>.errors (src/failures/catalog/catalogue.rs), each by the
#     name its declaration gives as its test and with its whole sentence, and the same
#     catalogue through `<program> request errors/list|show`.
#
# Usage: tests/errors/catalogue.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/errors/$RUN"
REPORT="$ROOT/report.txt"
mkdir -p "$ROOT"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh).
. tests/support/isolated.sh
BASELINES="--repository . --uncatalogued tests/errors/uncatalogued.json --untested tests/errors/untested.json"
# Where every area page's address starts (PAGES, src/failures/catalog/catalogue.rs).
PAGES_ROOT="https://github.com/$OWN_OWNER_REPOSITORY/blob/main/"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
run() {
  expected=$1
  shift
  set +e
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" <"${STDIN:-/dev/null}")
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: the last command's standard error is the whole refusal: the one PART, or
# the PARTs with the system's words between them (holed, tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the system's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }

errors_list_answers_every_functionality_with_its_causes() {
  run 0 errors list
  LIST=$out
  # Every cause, the product's own and those of the functionalities it uses from
  # another package (wisent-errors' telemetry), names its code, exit status and
  # test; the product's own are documented on the product's pages.
  printf '%s' "$LIST" | jq -e --arg pages "${PAGES_ROOT}docs/guide/errors/" '
    (.functionalities | length > 0)
    and all(.functionalities[]; all(.causes[]; .code != null and (.exit | type == "number") and (.test | contains("::"))))
    and all(.functionalities[] | select(.operation | startswith("'"${OWN_ID}"'."));
      all(.causes[]; .doc | startswith($pages)))' >/dev/null \
    || fail "errors list does not answer every cause with its code, exit, test and doc: $LIST"
  passed errors_list_answers_every_functionality_with_its_causes
}

# every_page_publishes_its_functionalities_catalogue PAGE: one area page against what
# errors list --markdown --page prints for it.
every_page_publishes_its_functionalities_catalogue() {
  [ -f "$1" ] || fail "a functionality is listed on $1, which this checkout does not hold"
  isolated "$BIN" errors list --markdown --page "$1" >"$ROOT/markdown.md" 2>"$ROOT/stderr" </dev/null \
    || fail "${OWN_ID} errors list --markdown --page $1 failed: $(cat "$ROOT/stderr")"
  echo "\$ ${OWN_ID} errors list --markdown --page $1" >>"$REPORT"
  sed -n '/^<!-- generated: '"${OWN_ID}"' errors list --markdown -->$/,$p' "$1" | sed 1d >"$ROOT/page.md"
  diff -u "$ROOT/page.md" "$ROOT/markdown.md" >>"$REPORT" \
    || fail "$1 differs from ${OWN_ID} errors list --markdown --page $1; regenerate its section below the marker"
  passed "$1 publishes exactly its functionalities' catalogue"
}

errors_show_lists_the_causes_a_functionality_meets() {
  run 0 errors show "${OWN_ID}.workspace.import"
  printf '%s' "$out" | jq -e '
    ([.met[] | select(.declared_by == "'"${OWN_ID}"'.workspace.import")] | length > 0)
    and ([.met[] | select(.declared_by == "'"${OWN_ID}"'.pairs.file")] | length > 0)
    and ([.met[] | select(.declared_by == "'"${OWN_ID}"'.workspace.store")] | length > 0)' >/dev/null \
    || fail "errors show does not list the causes the import meets through what it uses: $out"
  passed errors_show_lists_the_causes_a_functionality_meets
}

errors_check_passes_on_this_checkout() {
  # shellcheck disable=SC2086 # the baselines are flags and paths, split on purpose
  run 0 errors check $BASELINES
  passed errors_check_passes_on_this_checkout
}

# The functionalities declared, in declaration order, as errors list answers them.
show_refuses_an_undeclared_functionality() {
  run 2 errors show "${OWN_ID}.nothing"
  said "Error: showing the failure catalogue of ${OWN_ID}.nothing: no functionality of this $OWN_PROGRAM declares a catalogue under ${OWN_ID}.nothing; observed: declared functionalities: $(printf '%s' "$LIST" | jq -r '[.functionalities[].operation] | join(", ")'); fix: name one of the declared functionalities; \`$OWN_PROGRAM errors list\` prints them"
  passed show_refuses_an_undeclared_functionality
}

# The pages, in declaration order with a page repeated by the next functionality named
# once, as errors list answers their addresses.
markdown_refuses_a_page_no_functionality_is_listed_on() {
  run 2 errors list --markdown --page docs/guide/errors/nothing.md
  pages=$(printf '%s' "$LIST" | jq -r --arg root "$PAGES_ROOT" '[.functionalities[].docs | select(startswith($root)) | ltrimstr($root)]
    | reduce .[] as $page ([]; if length > 0 and .[-1] == $page then . else . + [$page] end) | join(", ")')
  said "Error: printing the catalogue sections of docs/guide/errors/nothing.md: no functionality is listed on docs/guide/errors/nothing.md; observed: pages: $pages; fix: name one of those pages, or leave --page out for every section"
  passed markdown_refuses_a_page_no_functionality_is_listed_on
}

check_refuses_an_unreadable_baseline() {
  run 2 errors check --uncatalogued "$ROOT/absent.json"
  said "Error: reading the uncatalogued-command baseline $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the baseline named; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name the baseline file the repository holds: tests/errors/uncatalogued.json for --uncatalogued, tests/errors/untested.json for --untested"
  passed check_refuses_an_unreadable_baseline
}

check_refuses_a_baseline_that_is_not_a_list() {
  printf '{"status": true}' >"$ROOT/object.json"
  run 1 errors check --untested "$ROOT/object.json"
  form="a JSON list of strings, as tests/errors/uncatalogued.json and tests/errors/untested.json are"
  said "Error: reading the untested-cause baseline $ROOT/object.json: it is JSON of another form than the untested-cause baseline, which is $form: a field it requires is missing, a field holds another type or value, or it is a document of another kind; observed: path: $ROOT/object.json (a file, 16 bytes, mode " \
    ", owner uid $(id -u)); at line " ", column " " the reader answered: " \
    "; fix: name the untested-cause baseline, which is $form; the reader's answer names the field that differs"
  passed check_refuses_a_baseline_that_is_not_a_list
}

check_finds_a_baseline_entry_no_longer_needed() {
  jq '. + ["workspace import"]' tests/errors/uncatalogued.json >"$ROOT/stale.json"
  run 1 errors check --repository . --uncatalogued "$ROOT/stale.json" --untested tests/errors/untested.json
  finding="the uncatalogued baseline still allows $OWN_PROGRAM workspace import, but a functionality names it now; remove it from the baseline"
  said "Error: checking the failure catalogue: 1 finding(s): a malformed declaration, a declared test the repository does not hold, a command no functionality names, or a baseline entry no longer needed; observed: findings: $finding; fix: fix each finding as it says: correct the declaration in src/failures, write the declared test, declare the command's failures, or remove the entry from its baseline"
  printf '%s' "$out" | jq -e --arg finding "$finding" '.findings == [$finding]' >/dev/null \
    || fail "errors check does not name the stale baseline entry: $out"
  passed check_finds_a_baseline_entry_no_longer_needed
}

the_request_answers_the_same_catalogue() {
  printf '{}' >"$ROOT/empty.json"
  STDIN="$ROOT/empty.json"
  run 0 request errors/list
  STDIN=
  [ "$(printf '%s' "$out" | jq -cS '.json.functionalities')" = "$(printf '%s' "$LIST" | jq -cS '.functionalities')" ] \
    || fail "request errors/list answers another catalogue than errors list"
  passed the_request_answers_the_same_catalogue
}

the_request_refuses_an_undeclared_functionality_with_its_cause() {
  printf '{"id": "'"${OWN_ID}"'.nothing"}' >"$ROOT/unknown.json"
  STDIN="$ROOT/unknown.json"
  run 1 request errors/show
  STDIN=
  printf '%s' "$out" | jq -se 'last | .json.cause.id == "functionality-unknown" and .json.cause.exit == 2' >/dev/null \
    || fail "request errors/show does not carry the declared cause: $out"
  passed the_request_refuses_an_undeclared_functionality_with_its_cause
}

errors_list_answers_every_functionality_with_its_causes
for page in $(printf '%s' "$LIST" | jq -r '.functionalities[] | select(.operation | startswith("'"${OWN_ID}"'.")) | .docs' | sort -u \
  | sed "s|^$PAGES_ROOT||"); do
  every_page_publishes_its_functionalities_catalogue "$page"
done
errors_show_lists_the_causes_a_functionality_meets
errors_check_passes_on_this_checkout
show_refuses_an_undeclared_functionality
markdown_refuses_a_page_no_functionality_is_listed_on
check_refuses_an_unreadable_baseline
check_refuses_a_baseline_that_is_not_a_list
check_finds_a_baseline_entry_no_longer_needed
the_request_answers_the_same_catalogue
the_request_refuses_an_undeclared_functionality_with_its_cause

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
