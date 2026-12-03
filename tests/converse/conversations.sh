#!/bin/sh
# Real test of the program's `converse` through the built binary: the four-layer
# fixture tests/runtime/harness.sh writes, with docs/examples/chat-template
# as its chat template, plays both the model and the simulated user.
#
#   * every prompt of docs/examples/prompts.json opens one conversation,
#     written as one JSON line into a directory not made yet: its prompt
#     index, the prompt as the first user message, then assistant and user
#     turns in alternation, never more assistant turns than --turns, and the
#     answer counts what the file holds;
#   * an output whose path runs through a file is refused (exit 1) with
#     nothing written and the file left as it was.
#
# One turn (`--turns 1`) is tests/tuning/runs/objectives.sh, a model without
# a chat template tests/runtime/encode.sh.
#
# Usage: tests/converse/conversations.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=converse . "$(dirname "$0")/../runtime/harness.sh"

CHAT="$ROOT/chat"
cp -R "$MODEL" "$CHAT"
cp docs/examples/chat-template/tokenizer_config.json "$CHAT/tokenizer_config.json"
CONVERSE="--model $CHAT --user-model $CHAT --prompts docs/examples/prompts.json --turns 2 --max-new-tokens 2 --max-sequence 128 --temperature 1 --seed 1"
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}

conversations_are_played_and_written() {
  played="$ROOT/played/conversations.jsonl"
  # shellcheck disable=SC2086
  run 0 converse $CONVERSE --output "$played"
  check "the answer names the file" "$(echo "$out" | jq -r .output)" "$played"
  check "one conversation per prompt" "$(echo "$out" | jq -r .conversations)" "2"
  check "the answer names the user model" "$(echo "$out" | jq -r .user_model)" "$CHAT"
  check "no adapter is attached" "$(echo "$out" | jq -r .adapter)" "null"
  check "the file holds one line per prompt" "$(wc -l <"$played" | tr -d ' ')" "2"
  check "the lines are the prompts in order" "$(jq -s -c '[.[].prompt_index]' "$played")" "[0,1]"
  check "each opens with its prompt" "$(jq -s -c '[.[].messages[0]]' "$played")" \
    "$(jq -c '[.prompts[] | {role: "user", content: .}]' docs/examples/prompts.json)"
  check "the turns alternate" \
    "$(jq -s '[.[].messages | to_entries[] | .value.role == (if .key % 2 == 0 then "user" else "assistant" end)] | all' "$played")" "true"
  check "no conversation has more than two assistant turns" \
    "$(jq -s '[.[].messages | map(select(.role == "assistant")) | length | . >= 1 and . <= 2] | all' "$played")" "true"
  check "the answer counts the assistant turns the file holds" "$(echo "$out" | jq -r .assistant_turns)" \
    "$(jq -s '[.[].messages[] | select(.role == "assistant")] | length' "$played")"
  check "no assistant turn is empty" "$(jq -s '[.[].messages[] | select(.role == "assistant") | .content | length > 0] | all' "$played")" "true"
  passed conversations_are_played_and_written
}

an_output_below_a_file_is_refused() {
  echo "kept" >"$ROOT/afile"
  # shellcheck disable=SC2086
  run 1 converse $CONVERSE --output "$ROOT/afile/conversations.jsonl"
  said "Error: creating the directory of the conversations ${OWN_ID} converse writes $ROOT/afile/conversations.jsonl: the path runs through a file: $ROOT/afile is not a directory, so nothing can be created below it; observed: path: $ROOT/afile/conversations.jsonl; $ROOT/afile: a file, 5 bytes, mode "
  said ", owner uid $(id -u); no conversation was played; the system answered: Not a directory (os error 20); fix: name a path that runs through directories only, or move $ROOT/afile out of the way"
  check "the file in the way is unchanged" "$(cat "$ROOT/afile")" "kept"
  passed an_output_below_a_file_is_refused
}

conversations_are_played_and_written
an_output_below_a_file_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
