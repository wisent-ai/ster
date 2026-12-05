# shellcheck shell=sh
# The environment the binary under test runs in, sourced after tests/support/names.sh once
# ROOT (this run's folder) and REPORT exist, before the test sets any variable of its own.
# Nothing of the caller's environment reaches the binary but PATH and the clock's TZ: its
# HOME and TMPDIR are folders of ROOT, and the authority the binary reaches, the release
# installed on this host, runs with a configuration file of the test's own (an empty one)
# and keeps its objects in a local store, a folder of ROOT (AUTHORITY_STORE), so no command
# reaches the operator's home, his configuration or the documents his authority keeps.
#
# isolated <program> [arg]...: runs the program so. The variables the binary reads that the
# test itself sets (the product's own and the authority's, by their prefixes; WISENT_ ones;
# the Hugging Face hub's HF_ ones; the XDG base directories; USER, the account a program
# keeps its state under, which a test that needs it names `example-person`) are passed on
# when the test has set them, and only then: the caller's own values are unset here. A test
# that needs a store the authority cannot use points AUTHORITY_STORE elsewhere for the
# commands that need it.
# isolated_exec does the same in place of the calling shell, so a program started as
# `isolated_exec <program> [arg]... &` is `$!` itself, which `kill "$!"` stops.
#
# unwaited: standard input without the lines a waiting program writes on standard error as
# it waits (`czekam: `, `koniec czekania: `, `blad czekania: `), each of which carries the
# clock's moments; the program's other words are compared whole.
#
# holed TEXT PART...: whether TEXT is the PARTs in order with one hole between each two, a
# hole being words neither the product nor the test chooses (a dependency's, the system's,
# the clock's: `the system answered: ...`, a file's mode), on one line; each hole is the
# shortest that lets the next PART follow it. An empty first or last PART lets TEXT open or
# close with a hole; one PART is TEXT whole.

# The variables the binary reads, by name. The test's own inputs (the product's TEST_ ones,
# which name the services a test reaches) are the caller's to give and never the binary's.
isolation_names() {
  env | sed -n -E -e "/^${OWN_PREFIX}TEST_/d" \
    -e "s/^((${OWN_PREFIX}|${AUTHORITY_PREFIX}|WISENT_|HF_|XDG_)[A-Za-z0-9_]*|USER)=.*/\\1/p"
}
for inherited in $(isolation_names); do unset "$inherited"; done
AUTHORITY_STORE="$ROOT/authority-store"
mkdir -p "$ROOT/home" "$ROOT/tmp" "$AUTHORITY_STORE"
echo '{}' >"$ROOT/authority-configuration.json"

isolated() { (isolated_exec "$@"); }

isolated_exec() {
  for kept in $(isolation_names) TZ; do
    if value=$(printenv "$kept"); then set -- "$kept=$value" "$@"; fi
  done
  exec env -i PATH="$PATH" HOME="$ROOT/home" TMPDIR="$ROOT/tmp/" \
    "${AUTHORITY_PREFIX}CONFIG=$ROOT/authority-configuration.json" \
    WC_STORAGE_BACKEND=local WC_LOCAL_STORAGE_PATH="$AUTHORITY_STORE" "$@"
}

unwaited() { grep -v -e '^czekam: ' -e '^koniec czekania: ' -e '^blad czekania: ' || true; }

holed() {
  holed_rest=$1
  shift
  case "$holed_rest" in "$1"*) holed_rest=${holed_rest#"$1"} ;; *) return 1 ;; esac
  shift
  while [ "$#" -gt 0 ]; do
    if [ "$#" -eq 1 ]; then
      case "$holed_rest" in *"$1") ;; *) return 1 ;; esac
      holed_hole=${holed_rest%"$1"}
    else
      case "$holed_rest" in *"$1"*) ;; *) return 1 ;; esac
      holed_hole=${holed_rest%%"$1"*}
    fi
    case "$holed_hole" in *"
"*) return 1 ;; esac
    holed_rest=${holed_rest#"$holed_hole$1"}
    shift
  done
  [ -z "$holed_rest" ]
}

# The release of the authority the binary reaches, as installed on this host (`--version`,
# as printed).
if command -v "$AUTHORITY_PROGRAM" >/dev/null; then
  echo "$AUTHORITY_PROGRAM: $(isolated "$AUTHORITY_PROGRAM" --version)" >>"$REPORT"
else
  echo "$AUTHORITY_PROGRAM: not installed on this host" >>"$REPORT"
fi
