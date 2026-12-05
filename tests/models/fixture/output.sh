# Sourced by tests/models/fixture.sh after its setup, never run alone: the
# output a fixture is written to, refused when it cannot be.

# The path is shown with U+FFFD in place of the byte that is not UTF-8.
an_output_named_in_bytes_that_are_not_text_is_refused() {
  create 2 "$ROOT/base/fixture.json" "$(printf "$ROOT/out-\377")"
  shown="$ROOT/out-$(printf '\357\277\275')"
  said "Error: choosing fixture output $shown: fixture output $shown cannot be passed to $OWN_NAME's UTF-8 checkpoint loader: its name holds bytes that are not UTF-8; observed: path: $shown; fix: give --output a directory whose path is UTF-8 text"
  passed an_output_named_in_bytes_that_are_not_text_is_refused
}

an_output_that_exists_is_refused() {
  create 2 "$ROOT/base/fixture.json" "$ROOT/base/out"
  said "Error: choosing fixture output $ROOT/base/out: fixture output $ROOT/base/out already exists; choose a new directory; existing files were not changed; observed: path: $ROOT/base/out (a directory, " \
    " bytes, mode " ", owner uid $ME); fix: give --output a directory that does not exist yet"
  [ -f "$ROOT/base/out/model.safetensors" ] || fail "the existing output was changed"
  passed an_output_that_exists_is_refused
}

an_output_in_a_closed_directory_is_refused() {
  mkdir -p "$ROOT/closed"
  chmod 000 "$ROOT/closed"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  create 1 "$ROOT/base/fixture.json" "$ROOT/closed/out"
  chmod 755 "$ROOT/closed"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: choosing fixture output $ROOT/closed/out: $OWN_NAME cannot tell whether $ROOT/closed/out exists: this account may not look inside $ROOT/closed; observed: $ROOT/closed: a directory, " \
    " bytes, mode 000, owner uid $ME; error kind PermissionDenied; the system answered: " \
    "; fix: give this account search access to $ROOT/closed (chmod u+x), or choose an output elsewhere"
  passed an_output_in_a_closed_directory_is_refused
}

an_output_in_a_read_only_directory_is_refused() {
  mkdir -p "$ROOT/read-only"
  chmod 555 "$ROOT/read-only"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  create 1 "$ROOT/base/fixture.json" "$ROOT/read-only/out"
  chmod 755 "$ROOT/read-only"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: creating fixture output directory $ROOT/read-only/out: this account may not create $ROOT/read-only/out: the directory above it does not let it write; observed: $ROOT/read-only: a directory, " \
    " bytes, mode 555, owner uid $ME; the system answered: " \
    "; nothing was written; fix: give this account write access to $ROOT/read-only (chmod u+w), or choose an output elsewhere"
  passed an_output_in_a_read_only_directory_is_refused
}

an_output_below_a_file_is_refused() {
  : >"$ROOT/a-file"
  create 1 "$ROOT/base/fixture.json" "$ROOT/a-file/out"
  said "Error: creating fixture output parent $ROOT/a-file: $ROOT/a-file cannot be created although this account may write beside it: a file stands where a directory of the path should be, or the disk is full or read-only; observed: $ROOT: a directory, " \
    " bytes, mode " ", owner uid $ME; error kind " "; the system answered: " \
    "; nothing was written; fix: see what stands on the way with \`ls -ln $ROOT\`, then choose an output whose parents are directories on a writable disk"
  passed an_output_below_a_file_is_refused
}
