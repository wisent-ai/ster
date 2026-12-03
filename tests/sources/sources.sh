#!/bin/sh
# Real test of the program's `sources` (`<program>.sources`), through the built binary: the listing
# names every adapter, a ShareGPT file, a DPO file and a Preferences pair set are
# discovered with what each gives, and an adapter the product does not have is refused with its
# declared sentence and exit status. `sources share` asks whether discoveries report
# their counts, keeps a no and a yes in the run's own configuration directory and reads
# each back, and an answer that cannot be kept is refused. Nothing is reported: no
# discovery runs after a yes, and no integration token is set.
#
# Usage: tests/sources/sources.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/sources/sources-$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
export HOME="$ROOT/home" XDG_STATE_HOME="$ROOT/state" XDG_DATA_HOME="$ROOT/data" XDG_CONFIG_HOME="$ROOT/config"
mkdir -p "$HOME"
export TMPDIR="$HOME"
unset "${OWN_PREFIX}${AUTHORITY_PREFIX}INTEGRATION_TOKEN"
check() {
  [ "$2" = "$3" ] || { echo "FAIL: $1: got '$2', expected '$3'" | tee -a "$REPORT" >&2; exit 1; }
  echo "ok: $1 = $2" >>"$REPORT"
}
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
run() {
  expected=$1
  shift
  set +e
  out=$("$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(cat "$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
said() {
  case "$err" in
    *"$1"*) ;;
    *) fail "expected '$1' in the refusal, got: $err" ;;
  esac
}
passed() { echo "ok: $1" >>"$REPORT"; }

the_listing_names_every_adapter() {
  run 0 sources
  for adapter in hugging-face-preferences openai-fine-tuning sharegpt alpaca dpo repeng sae-lens peft-lora-adapter preferences-comparisons; do
    [ "$(printf '%s' "$out" | jq --arg id "$adapter" '[.adapters[] | select(.adapter == $id and .kind == "E")] | length')" = 1 ] \
      || fail "the listing does not name $adapter as a source a command reads: $out"
  done
  passed the_listing_names_every_adapter
}

a_sharegpt_file_is_discovered_with_its_examples() {
  printf '%s\n' '{"conversations": [{"from": "human", "value": "Name a colour."}, {"from": "gpt", "value": "Blue."}]}' >"$ROOT/sharegpt.jsonl"
  run 0 sources discover sharegpt --path "$ROOT/sharegpt.jsonl"
  [ "$(printf '%s' "$out" | jq .examples)" = 1 ] || fail "the ShareGPT file gave no example: $out"
  passed a_sharegpt_file_is_discovered_with_its_examples
}

a_dpo_file_is_discovered_with_its_pairs() {
  printf '%s\n%s\n' '{"prompt": "Greet.", "chosen": "Hello.", "rejected": "Go away."}' '{"prompt": "Greet.", "chosen": "", "rejected": "No."}' >"$ROOT/dpo.jsonl"
  run 0 sources discover dpo --path "$ROOT/dpo.jsonl"
  [ "$(printf '%s' "$out" | jq .pairs)" = 1 ] || fail "the DPO file did not give one pair: $out"
  [ "$(printf '%s' "$out" | jq .left_out)" = 1 ] || fail "the DPO file's row without a chosen answer was not left out: $out"
  passed a_dpo_file_is_discovered_with_its_pairs
}

a_preferences_pair_set_is_discovered_with_its_pairs() {
  # Preferences exports a product pair set, not preference rows.
  printf '%s\n' '{"trait_name": "arena/helpful", "pairs": [{"positive": "Hello.", "negative": "Go away."}, {"positive": "Sure.", "negative": "No."}]}' >"$ROOT/preferences.pairs.json"
  run 0 sources discover preferences-comparisons --path "$ROOT/preferences.pairs.json"
  [ "$(printf '%s' "$out" | jq .pairs)" = 2 ] || fail "the Preferences pair set did not give two pairs: $out"
  printf '%s' "$out" | jq -e --arg program "$OWN_PROGRAM" '.read_by | contains("\($program) workspace import")' >/dev/null \
    || fail "the Preferences pair set is not directed to ${OWN_ID} workspace import: $out"
  printf '%s\n' '{"prompt": "Greet.", "chosen": "Hello.", "rejected": "Go away."}' >"$ROOT/preferences.rows.jsonl"
  run 0 sources discover preferences-comparisons --path "$ROOT/preferences.rows.jsonl"
  [ "$(printf '%s' "$out" | jq .found)" = false ] || fail "preference rows were taken for a Preferences pair set: $out"
  [ "$(printf '%s' "$out" | jq -r '.why_not | type')" = string ] || fail "preference rows as preferences-comparisons gave no reason: $out"
  passed a_preferences_pair_set_is_discovered_with_its_pairs
}

an_autoencoder_and_a_peft_adapter_are_discovered() {
  . tests/steering/autoencoder.sh
  autoencoder "$ROOT/sae" 8 8
  run 0 sources discover sae-lens --path "$ROOT/sae"
  [ "$(printf '%s' "$out" | jq '[.found, .features] | tostring')" = '"[true,4]"' ] \
    || fail "the autoencoder was not discovered with its 4 features: $out"
  printf '%s' "$out" | jq -e --arg program "$OWN_PROGRAM" '.read_by | contains("\($program) vector sae feature")' >/dev/null \
    || fail "the autoencoder is not directed to ${OWN_ID} vector sae feature: $out"
  mkdir -p "$ROOT/peft"
  printf '%s' '{"peft_type": "LORA", "r": 1, "lora_alpha": 1}' >"$ROOT/peft/adapter_config.json"
  header='{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[4,8]}}'
  { le64 "$(printf '%s' "$header" | wc -c | tr -d ' ')"; printf '%s' "$header"; repeat "$ZERO" 2; } >"$ROOT/peft/adapter_model.safetensors"
  run 0 sources discover peft-lora-adapter --path "$ROOT/peft"
  [ "$(printf '%s' "$out" | jq '[.found, .pairs] | tostring')" = '"[true,1]"' ] \
    || fail "the PEFT adapter was not discovered with its one pair: $out"
  printf '%s' "$out" | jq -e --arg program "$OWN_PROGRAM" '.read_by | contains("\($program) tune import --peft")' >/dev/null \
    || fail "the PEFT adapter is not directed to ${OWN_ID} tune import: $out"
  passed an_autoencoder_and_a_peft_adapter_are_discovered
}

an_unknown_adapter_is_refused() {
  run 2 sources discover IMP-BINARY-99 --path "$ROOT/dpo.jsonl"
  said "Error: discovering $ROOT/dpo.jsonl as IMP-BINARY-99: IMP-BINARY-99 is not an adapter of $OWN_ID"
  said "dpo"
  passed an_unknown_adapter_is_refused
}

an_adapter_named_by_its_requirement_number_is_refused_naming_its_name() {
  run 2 sources discover IMP-BINARY-06 --path "$ROOT/dpo.jsonl"
  said "Error: discovering $ROOT/dpo.jsonl as IMP-BINARY-06: IMP-BINARY-06 is the import plan's requirement number of an adapter, and $OWN_ID's adapters are named, not numbered"
  said "IMP-BINARY-06 stands for the adapter named dpo"
  passed an_adapter_named_by_its_requirement_number_is_refused_naming_its_name
}

an_answer_to_sharing_is_kept_and_read_back() {
  kept="$ROOT/config/$OWN_ID/sources-share.json"
  run 0 sources share
  check "the question names how to answer it" "$(echo "$out" | jq -r .answer_with)" "$OWN_ID sources share yes | no"
  check "the question is asked" "$(echo "$out" | jq -r --arg id "$OWN_ID" '.asked | startswith("May \($id) send, for each source it reads,")')" "true"
  [ ! -e "$kept" ] || fail "asking the question kept an answer in $kept"
  run 0 sources share no
  check "the answer is no" "$(echo "$out" | jq -r '[.share, .kept] | join(" ")')" "false $kept"
  check "the kept answer is no" "$(jq -r .share "$kept")" "false"
  subject=$(jq -r .subject "$kept")
  run 0 sources share
  check "the question reads the answer back" "$(echo "$out" | jq -c .)" "{\"change_with\":\"$OWN_ID sources share yes | no\",\"share\":false}"
  run 0 sources share yes
  check "the answer is yes" "$(jq -r .share "$kept")" "true"
  check "a changed answer keeps its subject" "$(jq -r .subject "$kept")" "$subject"
  [ -z "$(find "$ROOT/config/$OWN_ID" -name '.*.tmp')" ] || fail "keeping the answer left a draft in $ROOT/config/$OWN_ID"
  passed an_answer_to_sharing_is_kept_and_read_back
}

an_answer_to_sharing_that_cannot_be_kept_is_refused() {
  # XDG_CONFIG_HOME names a file, so the folder the answer goes in cannot be made.
  printf 'a file where the answer folder would go\n' >"$ROOT/config-is-a-file"
  export XDG_CONFIG_HOME="$ROOT/config-is-a-file"
  run 1 sources share no
  export XDG_CONFIG_HOME="$ROOT/config"
  said "Error: keeping whether discoveries report their counts: the answer, or the random id kept beside it, could not be made in the configuration directory; observed: the answer was not kept: whether import counts are shared is kept in $ROOT/config-is-a-file/$OWN_ID/sources-share.json, and it could not be written: Not a directory (os error 20); set XDG_CONFIG_HOME to a directory this user can write, then answer again; fix: set XDG_CONFIG_HOME to a directory this user can write, then answer again"
  check "the file in the way is unchanged" "$(cat "$ROOT/config-is-a-file")" "a file where the answer folder would go"
  passed an_answer_to_sharing_that_cannot_be_kept_is_refused
}

the_listing_names_every_adapter
a_sharegpt_file_is_discovered_with_its_examples
a_dpo_file_is_discovered_with_its_pairs
a_preferences_pair_set_is_discovered_with_its_pairs
an_autoencoder_and_a_peft_adapter_are_discovered
an_unknown_adapter_is_refused
an_adapter_named_by_its_requirement_number_is_refused_naming_its_name
an_answer_to_sharing_is_kept_and_read_back
an_answer_to_sharing_that_cannot_be_kept_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
