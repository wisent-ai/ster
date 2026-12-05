#!/bin/sh
# The check that a document names only the program commands the program has: the
# prevention of defect class 9b1dc108 (a specification names items the code
# does not implement, and nothing compares the two; class record B92B7811).
#
#   tests/docs/named-commands.sh FILE|DIR...
#
# Every Markdown file the arguments name is read, directories whole. In a
# fenced code block, a line that starts (after indentation and an optional
# `$ `) with the program and a lowercase word names a command: its words are taken
# one by one while the command so far has subcommands (its `--help` lists
# `Commands:`), and each must be one, so the program's `vector frobnicate` is refused
# while the program's `workspace select calm` and the program's `vector train  learn a vector`
# are read as a command and its values or description. A word that is not a
# lowercase word (a flag, a placeholder, a path, a comment) ends the command.
#
# Each command the program refuses is written on standard error as
#   <file>:<line>: names the program's `<words>`, which the program does not have: the program <words> --help exits <status>
# and the check exits 1; it exits 0 when every named command exists, and 2
# when no file or directory is named. BINARY selects the binary, default
# .build/kompilator/debug/<program>.
set -eu
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
if [ "$#" -eq 0 ]; then
  echo "usage: tests/docs/named-commands.sh FILE|DIR..." >&2
  exit 2  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/V3_chap02.html#tag_19_08_02
fi
refused=0

# named FILE: one `LINE WORD...` per command line of FILE's code blocks.
named() {
  awk '
    /^[[:space:]]*```/ { block = !block; next }
    block && /^[[:space:]]*(\$ )?'"${OWN_ID}"' [a-z]/ {
      text = $0
      sub(/^[[:space:]]*(\$ )?'"${OWN_ID}"' /, "", text)
      count = split(text, words, /[[:space:]]+/)
      command = ""
      for (i = 1; i <= count && words[i] ~ /^[a-z][a-z0-9-]*$/; i++) command = command " " words[i]
      print NR command
    }
  ' "$1"
}

# check FILE LINE WORD...: refuse the first word the program has no command for.
check() {
  file=$1
  line=$2
  shift 2
  prefix=""
  for word in "$@"; do
    if [ -n "$prefix" ]; then
      # A command without subcommands reads the words after it as its values.
      # shellcheck disable=SC2086 # the prefix is words, split on purpose
      "$BIN" $prefix --help 2>/dev/null </dev/null | grep -q '^Commands:$' || return 0
    fi
    candidate="${prefix:+$prefix }$word"
    set +e  # failure: whether `--help` answers is what tells a command from a non-command: its status is kept in status below
    # shellcheck disable=SC2086
    "$BIN" $candidate --help >/dev/null 2>&1 </dev/null
    status=$?
    set -e
    if [ "$status" -ne 0 ]; then
      echo "$file:$line: names \`${OWN_ID} $candidate\`, which ${OWN_ID} does not have: ${OWN_ID} $candidate --help exits $status" >&2
      refused=1
      return 0
    fi
    prefix=$candidate
  done
}

while IFS= read -r file; do
  [ -n "$file" ] || continue
  while IFS= read -r entry; do
    [ -n "$entry" ] || continue
    # shellcheck disable=SC2086 # the entry is a line number and words
    check "$file" $entry
  done <<EOF
$(named "$file")
EOF
done <<EOF
$(find "$@" -type f -name '*.md' | LC_ALL=C sort)
EOF
exit "$refused"
