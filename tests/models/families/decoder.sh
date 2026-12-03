#!/bin/sh
# Real test of how building a family's own blocks fails (`<program>.model.decoder`)
# through the built binary.
#
# The checkpoint is the tiny random DeepSeek-V4 `yujiepan/deepseek-v4-bf16-tiny-random`,
# downloaded from the Hub into this run's own HF_HOME; its first three layers
# route by token id through `mlp.gate.tid2eid`, an I64 table of one row of
# `num_experts_per_tok` experts per token. The unbroken copy is checked to load
# and answer first; then the test writes copies of the weights whose first
# routing table sends token 0 to expert 256, one past the 256 experts the
# layer stores, or keeps only token 0's row, so the prompt's first word has
# none, and asks the program's `generate` to load and run each.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/families/decoder.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/decoder-$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
# The binary runs under this run's own home and Hub cache, never the operator's.
export HOME="$ROOT/home" HF_HOME="$ROOT/home/huggingface"
mkdir -p "$HOME"
export TMPDIR="$HOME"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
generate() {
  expected=$1
  model=$2
  set +e
  out=$("$BIN" generate --model "$model" --prompt "the sea" --max-new-tokens 1 \
    --temperature 0 --seed 1 --chat-template off 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  # grep exits 1 when every line was a wait line; any other failure stops the run.
  err=$(grep -v '^czekam\|^koniec czekania\|^blad czekania' "$ROOT/stderr" || [ $? -eq 1 ])  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/grep.html
  printf '$ '"${OWN_ID}"' generate --model %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$model" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "loading $model exited $status, expected $expected: $err"
}
said() {
  case "$err" in
    *"$1"*) ;;
    *) fail "expected '$1' in the refusal, got: $err" ;;
  esac
}
passed() { echo "ok: $1" >>"$REPORT"; }

MODEL=yujiepan/deepseek-v4-bf16-tiny-random
generate 0 "$MODEL"
passed "the unbroken checkpoint loads and answers"
SNAPSHOT=
for dir in "$HF_HOME"/hub/models--yujiepan--deepseek-v4-bf16-tiny-random/snapshots/*/; do
  SNAPSHOT=$dir
done
[ -f "$SNAPSHOT/model.safetensors" ] || fail "the Hub download left no model.safetensors under $SNAPSHOT"

a_routing_table_naming_an_expert_past_the_layer_is_refused() {
  copy="$ROOT/route-outside"
  mkdir -p "$copy"
  for file in config.json tokenizer.json tokenizer_config.json chat_template.jinja; do
    cp -L "$SNAPSHOT/$file" "$copy/$file"
  done
  cp -L "$SNAPSHOT/model.safetensors" "$copy/model.safetensors"
  # A safetensors file is an 8-byte little-endian header length, the JSON
  # header, then the tensors at the offsets the header names.
  header=$(od -An -t u8 -N8 "$copy/model.safetensors" | tr -d ' ')
  entry=$(dd if="$copy/model.safetensors" bs=1 skip=8 count="$header" 2>/dev/null \
    | jq -c '."model.layers.0.mlp.gate.tid2eid"')
  [ "$(printf '%s' "$entry" | jq -r .dtype)" = I64 ] \
    || fail "layer 0's routing table is not the I64 table this test rewrites: $entry"
  experts=$(jq -r .n_routed_experts "$copy/config.json")
  [ "$experts" = 256 ] || fail "the checkpoint stores $experts experts, and this test writes expert 256"
  start=$(printf '%s' "$entry" | jq -r '.data_offsets[0]')
  # Token 0's first expert becomes 256: 0x100 as eight little-endian bytes.
  printf '\000\001\000\000\000\000\000\000' \
    | dd of="$copy/model.safetensors" bs=1 seek=$((8 + header + start)) conv=notrunc 2>/dev/null
  generate 1 "$copy"
  said "Error: reading the hash routing table of layer 0: layer 0's mlp.gate.tid2eid sends token 0 to expert 256, and the layer holds experts 0 to 256 exclusive; observed: tid2eid row 0: expert 256; experts: 256; fix: fetch the checkpoint's weights again from where it was published; a routing table names only the experts its layer stores"
  [ -z "$out" ] || fail "the refused load answered: $out"
  passed a_routing_table_naming_an_expert_past_the_layer_is_refused
}

# N as the eight little-endian bytes a safetensors file starts with.
le64() {
  n=$1
  i=0
  while [ "$i" -lt 8 ]; do
    printf "\\$(printf '%03o' $((n % 256)))"
    n=$((n / 256))
    i=$((i + 1))
  done
}

a_token_past_the_routing_table_is_refused() {
  copy="$ROOT/route-short"
  mkdir -p "$copy"
  for file in config.json tokenizer.json tokenizer_config.json chat_template.jinja; do
    cp -L "$SNAPSHOT/$file" "$copy/$file"
  done
  source="$SNAPSHOT/model.safetensors"
  # The prompt "the sea" starts with "the", after the begin-of-sequence token,
  # id 0, when the tokenizer prepends it: the one row kept routes id 0 and no
  # other, so "the" is the first id refused.
  bos=$(jq -r '.added_tokens[] | select(.content == "<｜begin▁of▁sentence｜>") | .id' "$copy/tokenizer.json")
  [ "$bos" = 0 ] || fail "the begin-of-sequence token is id $bos, and this test keeps the row of id 0 only"
  the=$(jq -r '.model.vocab["the"]' "$copy/tokenizer.json")
  [ "$the" -gt 0 ] || fail "the tokenizer spells \"the\" as $the, and this test needs an id past row 0"
  name=model.layers.0.mlp.gate.tid2eid
  header=$(od -An -t u8 -N8 "$source" | tr -d ' ')
  meta=$(dd if="$source" bs=1 skip=8 count="$header" 2>/dev/null)
  entry=$(printf '%s' "$meta" | jq -c --arg name "$name" '.[$name]')
  [ "$(printf '%s' "$entry" | jq -r .dtype)" = I64 ] \
    || fail "layer 0's routing table is not the I64 table this test rewrites: $entry"
  width=$(printf '%s' "$entry" | jq -r '.shape[1]')
  start=$(printf '%s' "$entry" | jq -r '.data_offsets[0]')
  end=$(printf '%s' "$entry" | jq -r '.data_offsets[1]')
  keep=$((width * 8))
  cut=$((end - start - keep))
  # The table shrinks to its first row; every tensor stored after it moves
  # up by the bytes cut out.
  shrunk=$(printf '%s' "$meta" | jq -c --arg name "$name" --argjson start "$start" \
    --argjson end "$end" --argjson keep "$keep" --argjson cut "$cut" '
    with_entries(
      if .key == $name then .value.shape[0] = 1 | .value.data_offsets[1] = $start + $keep
      elif (.value.data_offsets? // [-1])[0] >= $end then .value.data_offsets |= map(. - $cut)
      else . end)')
  length=$(printf '%s' "$shrunk" | wc -c | tr -d ' ')
  pad=$(((8 - length % 8) % 8))
  {
    le64 $((length + pad))
    printf '%s' "$shrunk"
    i=0
    while [ "$i" -lt "$pad" ]; do
      printf ' '
      i=$((i + 1))
    done
    tail -c +$((8 + header + 1)) "$source" | head -c $((start + keep))
    tail -c +$((8 + header + end + 1)) "$source"
  } >"$copy/model.safetensors"
  stored=$(($(wc -c <"$source") - cut - header + length + pad))
  [ "$(wc -c <"$copy/model.safetensors")" -eq "$stored" ] \
    || fail "the rewritten weights hold $(wc -c <"$copy/model.safetensors") bytes, expected $stored"
  generate 1 "$copy"
  said "Error: routing token id $the through a hash layer's mlp.gate.tid2eid: the tokenizer spelled token id $the, and the checkpoint's routing table names experts for token ids 0 to 1 exclusive: the tokenizer is not the one the table was written for; observed: token id: $the; rows of tid2eid: 1; fix: load the checkpoint with the tokenizer it was published with; a hash-routed layer routes only the ids its tid2eid has a row for"
  [ -z "$out" ] || fail "the refused run answered: $out"
  passed a_token_past_the_routing_table_is_refused
}

a_routing_table_naming_an_expert_past_the_layer_is_refused
a_token_past_the_routing_table_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
