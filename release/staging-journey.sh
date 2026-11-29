#!/bin/sh
# Staging journey of a Wisent program release: one program of the release
# staging just installed in this account ($HOME, the staging account) is run
# as a person runs it. Its arguments are the program's path in the release
# archive and how it is asked:
#
#   --version  it must answer with the version the release was cut at; a
#              candidate naming another version is not the release staged;
#   --help     it must answer its usage and exit 0, running nothing; a
#              candidate that cannot start on this platform fails here.
set -eu

# An exit status above zero is a failure, as POSIX defines a command's:
# https://pubs.opengroup.org/onlinepubs/9799919799/utilities/V3_chap02.html#tag_19_08_02
failed=1
# A run given other arguments ends with 2, incorrect usage, as Bash declares it:
# https://www.gnu.org/software/bash/manual/html_node/Exit-Status.html
misused=2

: "${WISENT_VERSION:?the delivery worker names the released version in WISENT_VERSION; run this through stado release stage}"
: "${WISENT_PRODUCT:?the delivery worker names the product in WISENT_PRODUCT; run this through stado release stage}"

# Exactly the program path and the question: a second argument, and no third.
if [ "$#" -ne 2 ] || [ -z "$2" ]; then
  printf 'staging-journey.sh takes the program path in the release archive and --version or --help, not: %s\n' "$*" >&2
  exit "$misused"
fi
member="$1"
asked="$2"
program="$HOME/.local/lib/$WISENT_PRODUCT/$member"
if [ ! -x "$program" ]; then
  printf 'staging installed no runnable %s; the release archive must hold %s (the stage map of .wisent-release.json)\n' "$program" "$member" >&2
  exit "$failed"
fi
case "$asked" in
  --version)
    said="$("$program" --version)"
    case "$said" in
      *"$WISENT_VERSION"*) : ;;
      *)
        printf 'the staged %s answers --version with %s, not the released %s\n' "$member" "$said" "$WISENT_VERSION" >&2
        exit "$failed"
        ;;
    esac
    ;;
  --help)
    said="$("$program" --help)"
    if [ -z "$said" ]; then
      printf 'the staged %s answers --help with nothing\n' "$member" >&2
      exit "$failed"
    fi
    ;;
  *)
    printf 'staging-journey.sh asks a program --version or --help, not %s\n' "$asked" >&2
    exit "$misused"
    ;;
esac
printf 'staged %s %s answers %s:\n%s\n' "$WISENT_PRODUCT" "$member" "$asked" "$said"
