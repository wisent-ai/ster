#!/bin/sh
# Real test of how the product's workspace fails, through the built binary, in a
# workspace this run creates under its own directory.
#
# Every cause src/failures/workspace declares and a local workspace can
# provoke is driven through the command a person types: a missing home, a
# workspace document that cannot be read, is not its document or is of
# another schema, a workspace under a file, one that cannot be written (the
# import is undone), an unknown set, an invalid or underivable name, a taken
# name, a destination outside the index, a destination the commit finds
# although the check before it did not, a leftover staging file, selecting
# the active set, a copy that cannot be deleted (the set is kept, and removing
# it works once the directory allows it), and a run without --pairs with no
# active set, an active set the workspace does not hold, and one whose copy is
# gone. Each refusal is asserted with its declared sentence and exit status,
# and the workspace on disk is read after it. A refused import is also run
# through `<program> request workspace/import`, whose result carries the cause.
#
# Usage: tests/workspace/failures.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA= . "$(dirname "$0")/harness.sh"
# The command that reads the active pair set when --pairs is left out.
INSPECT="pairs inspect --dedupe-bits 3 --dedupe-bands 4 --unbalanced-ratio 3"
cp "$SRC/calm.json" "$SRC/---.json"
a_workspace_without_a_home_is_refused() {
  fresh
  PREFIX="env -u HOME -u XDG_DATA_HOME"
  run 1 workspace show
  PREFIX=
  said "locating the $OWN_NAME workspace: neither XDG_DATA_HOME nor HOME is set; observed: XDG_DATA_HOME is unset; HOME is unset; fix: set XDG_DATA_HOME, or HOME, to the directory the workspace lives under"
  [ ! -e "$WS" ] || fail "a refused run wrote $WS"
  passed a_workspace_without_a_home_is_refused
}

an_unreadable_workspace_is_refused() {
  fresh
  mkdir -p "$WS/workspace.json"
  run 1 workspace show
  said "reading the $OWN_NAME workspace $WS/workspace.json: $WS/workspace.json is a directory, and the $OWN_NAME workspace is one file; observed: path: $WS/workspace.json (a directory, "
  passed an_unreadable_workspace_is_refused
}

a_workspace_that_is_not_its_document_is_refused() {
  fresh
  mkdir -p "$WS"
  printf '{' >"$WS/workspace.json"
  run 1 workspace show
  said "reading the $OWN_NAME workspace $WS/workspace.json: it ends before its JSON value closes: it was cut short while it was written (a full disk, a process stopped midway); observed: path: $WS/workspace.json (a file, 1 bytes, "
  said "; fix: write the $OWN_NAME workspace again; it is the record $OWN_NAME writes itself (restore it from a copy, or move it aside and import the pair sets again with \`$OWN_PROGRAM workspace import\`)"
  check "the document is left as it was" "$(cat "$WS/workspace.json")" "{"
  passed a_workspace_that_is_not_its_document_is_refused
}

a_workspace_of_another_schema_is_refused() {
  fresh
  mkdir -p "$WS"
  printf '{"schema": "'"${OWN_ID}"'.workspace.v0"}' >"$WS/workspace.json"
  run 1 workspace select calm
  said "reading the $OWN_NAME workspace $WS/workspace.json: unsupported $OWN_NAME workspace schema ${OWN_ID}.workspace.v0; this $OWN_PROGRAM reads ${OWN_ID}.workspace.v1; observed: schema: ${OWN_ID}.workspace.v0; fix: read it with the $OWN_PROGRAM that wrote it"
  passed a_workspace_of_another_schema_is_refused
}

a_workspace_under_a_file_is_refused() {
  fresh
  : >"$ROOT/afile"
  PREFIX="env XDG_DATA_HOME=$ROOT/afile"
  run 1 workspace import "$SRC/calm.json"
  PREFIX=
  said "creating the $OWN_NAME workspace directory $ROOT/afile/$OWN_ID/pairs: the path runs through a file: $ROOT/afile is not a directory, so nothing can be created below it; observed: path: $ROOT/afile/$OWN_ID/pairs; $ROOT/afile: a file, 0 bytes, "
  said "; nothing was written under $ROOT/afile/$OWN_ID; the system answered: "
  said "; fix: name a path that runs through directories only, or move $ROOT/afile out of the way"
  passed a_workspace_under_a_file_is_refused
}

a_read_only_workspace_is_refused_and_the_import_undone() {
  fresh
  run 0 workspace import "$SRC/calm.json"
  before=$(cat "$WS/workspace.json")
  chmod 555 "$WS"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  run 1 workspace import "$SRC/other.json" --name second
  chmod 755 "$WS"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "importing $SRC/other.json as second was undone: $WS/pairs/second.json was removed"
  said "creating the draft of the $OWN_NAME workspace $WS/workspace.json."
  said ".tmp: this account may not change $WS or $WS/workspace.json."
  said "; nothing was written; $WS/workspace.json is unchanged; the system answered: "
  said "; fix: give this account write access to $WS (\`chmod u+w $WS\` as its owner), or name a path in a directory it may write"
  [ ! -e "$WS/pairs/second.json" ] || fail "the undone import left $WS/pairs/second.json"
  check "the workspace document is unchanged" "$(cat "$WS/workspace.json")" "$before"
  passed a_read_only_workspace_is_refused_and_the_import_undone
}

an_unknown_set_is_refused() {
  fresh
  run 1 workspace select ghost
  said "finding pair set ghost: the $OWN_NAME workspace holds no pair set named ghost; it holds none — import one with \`$OWN_PROGRAM workspace import\`; observed: workspace: $WS/workspace.json; fix: name a set the workspace holds"
  run 0 workspace import "$SRC/calm.json"
  run 1 workspace remove ghost
  said "the $OWN_NAME workspace holds no pair set named ghost; it holds calm; observed"
  check "the set is still held" "$(jq -r '.pair_sets[].id' "$WS/workspace.json")" "calm"
  passed an_unknown_set_is_refused
}

an_invalid_name_is_refused() {
  fresh
  run 2 workspace import "$SRC/calm.json" --name=-bad
  said "naming the imported set -bad: pair-set name must start with an ASCII letter or digit and contain only letters, digits, dots, underscores, or hyphens; observed: --name -bad; fix: pass a --name such as my-pairs"
  check "the report says rejected" "$(echo "$out" | jq -r .status)" "rejected"
  check "the report names the cause" "$(echo "$out" | jq -r .cause.id)" "name-invalid"
  [ ! -e "$WS/workspace.json" ] || fail "a rejected import wrote $WS/workspace.json"
  passed an_invalid_name_is_refused
}

a_file_name_without_letters_needs_a_name() {
  fresh
  run 2 workspace import "$SRC/---.json"
  said "deriving a pair-set id from $SRC/---.json: $SRC/---.json has no ASCII letter or digit in its file name, so no pair-set id can be derived from it; observed: file name: ---.json; fix: name the set with --name"
  [ ! -e "$WS/workspace.json" ] || fail "a rejected import wrote $WS/workspace.json"
  passed a_file_name_without_letters_needs_a_name
}

a_taken_name_is_refused_and_the_first_set_kept() {
  fresh
  run 0 workspace import "$SRC/calm.json"
  before=$(cat "$WS/workspace.json")
  run 1 workspace import "$SRC/other.json" --name calm
  said "importing $SRC/other.json as calm: pair-set name conflicts with existing content; observed: calm holds $WS/pairs/calm.json, a different set; fix: choose another --name to preserve $WS/pairs/calm.json"
  check "the report says conflicting" "$(echo "$out" | jq -r .status)" "conflicting"
  printf '{"source": "%s", "name": "calm"}' "$SRC/other.json" >"$ROOT/body.json"
  STDIN="$ROOT/body.json"
  run 1 request workspace/import
  STDIN=
  check "the request's result carries the cause" "$(echo "$out" | jq -sr 'last | .json.cause.id')" "name-conflict"
  check "the cause names the CLI's exit status" "$(echo "$out" | jq -sr 'last | .json.cause.exit')" "1"
  check "the cause names the functionality that declares it" "$(echo "$out" | jq -sr 'last | .json.cause.functionality')" "${OWN_ID}.workspace.import"
  check "the cause links its line on the workspace page" "$(echo "$out" | jq -sr 'last | .json.cause.docs')" \
    "https://github.com/$OWN_OWNER_REPOSITORY/blob/main/docs/guide/errors/workspace.md#${OWN_ID}-workspace-import-name-conflict"
  check "the first set keeps its pairs" "$(jq '.pairs | length' "$WS/pairs/calm.json")" "8"
  check "the workspace document is unchanged" "$(cat "$WS/workspace.json")" "$before"
  passed a_taken_name_is_refused_and_the_first_set_kept
}

a_file_outside_the_index_is_not_replaced() {
  fresh
  mkdir -p "$WS/pairs"
  printf '{}' >"$WS/pairs/calm.json"
  run 1 workspace import "$SRC/calm.json"
  said "importing $SRC/calm.json as calm: the destination already exists outside the $OWN_NAME workspace index; it was not replaced; observed: file: $WS/pairs/calm.json; fix: move $WS/pairs/calm.json out of the workspace, or import the set under another --name"
  check "the file outside the index is kept" "$(cat "$WS/pairs/calm.json")" "{}"
  passed a_file_outside_the_index_is_not_replaced
}

a_leftover_staging_file_is_refused() {
  fresh
  mkdir -p "$WS/pairs"
  # The staging file carries the importing process's id.
  BEFORE="touch \"$WS/pairs/.calm.\$\$.incoming\""
  run_as_pid 1 workspace import "$SRC/calm.json"
  BEFORE=
  said "Error: staging the import of $SRC/calm.json as calm: a staging file of an earlier import that did not finish is in the way; observed: staging file: $WS/pairs/.calm.$pid.incoming; fix: remove $WS/pairs/.calm.$pid.incoming: no workspace entry records it"
  [ -f "$WS/pairs/.calm.$pid.incoming" ] || fail "the refused import removed the staging file it did not write"
  [ ! -e "$WS/pairs/calm.json" ] || fail "the refused import wrote $WS/pairs/calm.json"
  [ ! -e "$WS/workspace.json" ] || fail "the refused import wrote $WS/workspace.json"
  passed a_leftover_staging_file_is_refused
}

# A link whose target is missing is no destination to the check before the
# copy is staged, which follows the link and finds nothing, and is one to the
# commit, which links the staged copy into place: a destination written
# between the two, made without a race.
a_destination_appearing_mid_import_is_not_replaced() {
  fresh
  mkdir -p "$WS/pairs"
  ln -s "$ROOT/nowhere.json" "$WS/pairs/calm.json"
  run_as_pid 1 workspace import "$SRC/calm.json"
  said "Error: importing $SRC/calm.json as calm: the destination appeared while the import was being committed; it was not replaced; observed: file: $WS/pairs/calm.json; $WS/pairs/.calm.$pid.incoming was removed; fix: move $WS/pairs/calm.json out of the workspace, or import the set under another --name"
  check "the report says conflicting" "$(echo "$out" | jq -r .status)" "conflicting"
  check "the report names the cause" "$(echo "$out" | jq -r .cause.id)" "destination-appeared"
  check "the destination is the link it was" "$(readlink "$WS/pairs/calm.json")" "$ROOT/nowhere.json"
  [ ! -e "$ROOT/nowhere.json" ] || fail "the refused import wrote through the link to $ROOT/nowhere.json"
  [ ! -e "$WS/pairs/.calm.$pid.incoming" ] || fail "the refused import left its staging file"
  [ ! -e "$WS/workspace.json" ] || fail "the refused import wrote $WS/workspace.json"
  passed a_destination_appearing_mid_import_is_not_replaced
}

selecting_the_active_set_is_refused() {
  fresh
  run 0 workspace import "$SRC/calm.json"
  run 1 workspace select calm
  said "selecting pair set calm: pair set calm is already the active one; observed: active pair set: calm; fix: nothing needs doing"
  check "calm stays active" "$(jq -r .active_pair_set "$WS/workspace.json")" "calm"
  passed selecting_the_active_set_is_refused
}

a_copy_that_cannot_be_deleted_keeps_the_set() {
  fresh
  run 0 workspace import "$SRC/calm.json"
  chmod 555 "$WS/pairs"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  run 1 workspace remove calm
  chmod 755 "$WS/pairs"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "removing the copy of pair set calm $WS/pairs/calm.json: this account may not change $WS/pairs or $WS/pairs/calm.json: their permission bits or owner keep this account out; observed: path: $WS/pairs/calm.json (a file, "
  said "; the workspace still holds calm; nothing was changed; the system answered: "
  said "; fix: give this account write access to $WS/pairs (\`chmod u+w $WS/pairs\` as its owner), or name a path in a directory it may write"
  check "the workspace still holds calm" "$(jq -r '.pair_sets[].id' "$WS/workspace.json")" "calm"
  check "calm is still active" "$(jq -r .active_pair_set "$WS/workspace.json")" "calm"
  [ -f "$WS/pairs/calm.json" ] || fail "the kept set lost its copy"
  run 0 workspace remove calm
  [ ! -e "$WS/pairs/calm.json" ] || fail "removing calm again left its copy"
  check "the workspace holds nothing" "$(jq -c .pair_sets "$WS/workspace.json")" "[]"
  passed a_copy_that_cannot_be_deleted_keeps_the_set
}

a_run_without_pairs_and_no_active_set_is_refused() {
  fresh
  run 1 $INSPECT
  said "choosing the pair set to read: no active $OWN_NAME pair set; observed: the workspace holds none; fix: pass --pairs, select an imported set with \`$OWN_PROGRAM workspace select <id>\`, or import one with \`$OWN_PROGRAM workspace import\`"
  passed a_run_without_pairs_and_no_active_set_is_refused
}

an_active_set_the_workspace_does_not_hold_is_refused() {
  fresh
  run 0 workspace import "$SRC/calm.json"
  jq '.active_pair_set = "ghost"' "$WS/workspace.json" >"$ROOT/workspace.json"
  mv "$ROOT/workspace.json" "$WS/workspace.json"
  run 1 $INSPECT
  said "choosing the pair set to read: the $OWN_NAME workspace names ghost active but holds no pair set by that name; observed: it holds calm; fix: select a set it holds with \`$OWN_PROGRAM workspace select <id>\`, or pass --pairs"
  passed an_active_set_the_workspace_does_not_hold_is_refused
}

an_active_set_whose_copy_is_gone_is_refused() {
  fresh
  run 0 workspace import "$SRC/calm.json"
  mv "$WS/pairs/calm.json" "$ROOT/moved.json"
  run 1 $INSPECT
  said "reading the active pair set calm: active $OWN_NAME pair set is missing: $WS/pairs/calm.json; observed: the workspace records calm at $WS/pairs/calm.json; fix: import it again with \`$OWN_PROGRAM workspace import\`"
  passed an_active_set_whose_copy_is_gone_is_refused
}

a_workspace_without_a_home_is_refused
an_unreadable_workspace_is_refused
a_workspace_that_is_not_its_document_is_refused
a_workspace_of_another_schema_is_refused
a_workspace_under_a_file_is_refused
a_read_only_workspace_is_refused_and_the_import_undone
an_unknown_set_is_refused
an_invalid_name_is_refused
a_file_name_without_letters_needs_a_name
a_taken_name_is_refused_and_the_first_set_kept
a_file_outside_the_index_is_not_replaced
a_leftover_staging_file_is_refused
a_destination_appearing_mid_import_is_not_replaced
selecting_the_active_set_is_refused
a_copy_that_cannot_be_deleted_keeps_the_set
a_run_without_pairs_and_no_active_set_is_refused
an_active_set_the_workspace_does_not_hold_is_refused
an_active_set_whose_copy_is_gone_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
