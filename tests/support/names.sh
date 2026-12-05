#!/bin/sh
# The product's own names, read from wisent-names.json at the checkout's top, for every
# shell test: PROGRAM is the command people type, and BIN the built binary a test runs
# (the one the variable <environment prefix>BIN names, else kompilator's debug build).
#
# Usage: . tests/support/names.sh   (from the checkout's top)
PROGRAM=$(jq -r '.own.program' wisent-names.json)
PRODUCT_VARIABLE="$(jq -r '.own.environment_prefix' wisent-names.json)BIN"
BIN=$(printenv "$PRODUCT_VARIABLE" || printf '%s' ".build/kompilator/debug/$PROGRAM")
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
# The product the release manifest releases: staging unpacks the release under it.
NAMES_RELEASE=$(jq -er .product .wisent-release.json)

# Sourced by a test right after it moves to the checkout's root
# (`. tests/support/names.sh`): the product's names as wisent-names.json at the
# checkout's root holds them, so a rename reaches each test with no edit.
#
# OWN_ID, OWN_NAME, OWN_PROGRAM, OWN_STATE_DIRECTORY, OWN_PREFIX (the
# prefix of every variable the program reads) and OWN_OWNER_REPOSITORY (its
# GitHub repository, owner/name) are the fields of `own`. A
# state, data or configuration directory the program keeps under an XDG base
# directory is named by OWN_ID: "$XDG_STATE_HOME/$OWN_ID".
#
# A variable the program reads is named by OWN_PREFIX and its suffix:
#   export "${OWN_PREFIX}REWARD_BEARER"="$TOKEN"   every later command
#   unset "${OWN_PREFIX}REWARD_BEARER"             none of them
#
# An expected message names the product as the program writes it: its name
# by "$OWN_NAME", a command by "\`$OWN_PROGRAM <verb>\`", its id (a consumer,
# a directory) by "$OWN_ID", a link by "$OWN_OWNER_REPOSITORY". Schema,
# functionality and adapter ids (ster.workspace.v1, ster.errors, hugging-face-preferences)
# and the fields of stored artifacts stay as they are written.
own_name_of() {
  jq -er ".own.$1" wisent-names.json
}
OWN_ID=$(own_name_of id)
OWN_NAME=$(own_name_of name)
OWN_PROGRAM=$(own_name_of program)
OWN_STATE_DIRECTORY=$(own_name_of state_directory)
OWN_PREFIX=$(own_name_of environment_prefix)
OWN_OWNER_REPOSITORY=$(own_name_of owner_repository)

# The authority's names, as the same record holds them: AUTHORITY_PROGRAM
# the command, AUTHORITY_NAME as sentences write it, AUTHORITY_PREFIX the
# prefix of its variables. The gateway a pair generator writes through is
# GATEWAY_ID, which the record brings in no record of.
AUTHORITY_PROGRAM=$(jq -er .authority.program wisent-names.json)
AUTHORITY_NAME=$(jq -er .authority.name wisent-names.json)
AUTHORITY_PREFIX=$(jq -er .authority.environment_prefix wisent-names.json)
GATEWAY_ID=brama
AUTHORITY_ID=$(jq -er .authority.id wisent-names.json)
AUTHORITY_STATE_DIRECTORY=$(jq -er .authority.state_directory wisent-names.json)
GATEWAY_NAME=Brama

# own_value SUFFIX: the value of the product's variable SUFFIX, empty when unset.
own_value() {
  printenv "${OWN_PREFIX}$1" || true  # failure: printenv exits 1 for an unset variable, which reads as empty
}

# required_own SUFFIX WHAT: the value of the product's variable SUFFIX, or a
# refusal on standard error naming it and WHAT it must hold, exiting 1.
required_own() {
  required_value=$(own_value "$1")
  [ -n "$required_value" ] || { printf 'set %s%s to %s\n' "$OWN_PREFIX" "$1" "$2" >&2; exit 1; }
  printf '%s' "$required_value"
}
