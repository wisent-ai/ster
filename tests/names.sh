# shellcheck shell=sh
# Sourced by a test right after it moves to the checkout's root
# (`. tests/names.sh`): the product's names as wisent-names.json at the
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
