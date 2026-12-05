# shellcheck shell=sh
# What the tests under tests/tuning/memory/ share, sourced after
# ../harness.sh: a real run kept under a name, and the check that two real
# runs — one as the model trains by default, one with a memory flag —
# report the same losses and write the same adapter.
#
# The two runs take the same sums in another order, which moves an F32 by a
# few units in its last place (a 24-bit significand, IEEE 754-2019 §3.6:
# about 1e-7 of the value). Each run steps its weights at the harness's
# learning rate of 0.001, so a wrong gradient moves a weight by about that
# much. TOLERANCE stands two orders of magnitude from each.
TOLERANCE=0.00001

# The tiles every tiled run attends in: two queries by three keys, so no
# tile boundary of one axis falls on one of the other and most tiles of the
# fixture's prompts are cut by the causal mask.
TILES="--attention-query-tile 2 --attention-key-tile 3"

# trained NAME FILE COMMAND DEFAULTS [FLAG VALUE]...: a real run of the program tune
# COMMAND writing $ROOT/NAME/FILE, its answer kept as $ROOT/NAME/answer.json.
trained() {
  name=$1
  file=$2
  command=$3
  defaults=$4
  shift 4
  mkdir -p "$ROOT/$name"
  tune 0 "$command" "$defaults" --output "$ROOT/$name/$file" "$@"
  printf '%s' "$out" >"$ROOT/$name/answer.json"
}

# floats_of FILE OUT: every F32 the safetensors FILE stores, in order, one
# per line of OUT.
floats_of() {
  length=$(od -An -t u8 -N 8 "$1" | tr -d ' ')
  od -An -v -t f4 -j $((8 + length)) "$1" | tr -s ' ' '\n' | sed '/^$/d' >"$2"
}

# apart WHAT PAIRS: the first line of PAIRS whose two numbers differ by more
# than TOLERANCE, said as WHAT; nothing when every line agrees.
apart() {
  awk -v tolerance="$TOLERANCE" -v what="$1" '{
    difference = $1 - $2
    if (difference < 0) difference = -difference
    if (difference > tolerance) { printf "%s %d: %s against %s", what, NR, $1, $2; exit }
  }' "$2"
}

# same_losses FIRST SECOND: the runs $ROOT/FIRST and $ROOT/SECOND report the
# same first and final loss.
same_losses() {
  for field in first_loss final_loss; do
    printf '%s %s\n' \
      "$(jq -er ".report.$field" "$ROOT/$1/answer.json")" \
      "$(jq -er ".report.$field" "$ROOT/$2/answer.json")" >"$ROOT/$2/$field.txt"
    differs=$(apart "$field" "$ROOT/$2/$field.txt")
    [ -z "$differs" ] || fail "$2 does not report the losses $1 does: $differs"
  done
}

# same_adapters FIRST SECOND: the runs $ROOT/FIRST and $ROOT/SECOND report the
# same losses and wrote adapters of the same tensors holding the same values.
same_adapters() {
  same_losses "$1" "$2"
  first="$ROOT/$1/adapter.safetensors"
  second="$ROOT/$2/adapter.safetensors"
  [ "$(header "$first" | jq -S 'del(.__metadata__)')" = "$(header "$second" | jq -S 'del(.__metadata__)')" ] \
    || fail "$2 wrote other tensors than $1"
  floats_of "$first" "$ROOT/$2/first.txt"
  floats_of "$second" "$ROOT/$2/second.txt"
  [ -s "$ROOT/$2/first.txt" ] || fail "$1 wrote an adapter holding no values"
  paste "$ROOT/$2/first.txt" "$ROOT/$2/second.txt" >"$ROOT/$2/values.txt"
  differs=$(apart "adapter value" "$ROOT/$2/values.txt")
  [ -z "$differs" ] || fail "$2 wrote another adapter than $1: $differs"
}

# hub NAME REPO PROGRAM: REPO's checkpoint, fetched from the Hub into this
# run's own cache by a real program's `generate`, copied to $ROOT/NAME with its
# config.json rewritten by the jq PROGRAM.
hub() {
  run 0 generate --model "$2" --prompt "the sea" --max-new-tokens 1 \
    --temperature 0 --seed 1 --chat-template off
  snapshot=
  for dir in "$HF_HOME/hub/models--$(printf '%s' "$2" | sed 's|/|--|g')"/snapshots/*/; do
    snapshot=$dir
  done
  [ -f "${snapshot}config.json" ] || fail "the Hub download of $2 left no config.json"
  mkdir -p "$ROOT/$1"
  for file in "$snapshot"*; do
    cp -L "$file" "$ROOT/$1/"
  done
  jq "$3" "${snapshot}config.json" >"$ROOT/$1/config.json"
}
