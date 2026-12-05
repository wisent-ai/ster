#!/bin/sh
# Real test of how sampling a continuation fails (`<program>.runtime.generate`)
# and what `<program> generate` refuses before any weight is read
# (`<program>.generate`), on the four-layer fixture, whose context holds 256
# positions: a token budget of zero is refused with exit status 2, a prompt
# of 300 words, each one token, before anything is sampled; a temperature
# whose reciprocal f32 cannot hold (not a number, or below f32's smallest
# normal number) with exit status 2, before anything is sampled; a --vector
# without its --strength, a system turn that cannot be read or holds no
# text, and answers whose file cannot be written.
# Usage: tests/runtime/generate.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=generate
. "$(dirname "$0")/harness.sh"

no_new_token_is_refused() {
  run 2 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 0 --temperature 0 --seed 1
  # The fixture's whitespace tokenizer has no post-processor: "describe the sea ." is 4 tokens.
  said "Error: sampling a continuation: max_new_tokens must be greater than zero, or there is nothing to sample; observed: --max-new-tokens 0; the prompt is 4 tokens of $MODEL; fix: give --max-new-tokens at least 1"
  passed no_new_token_is_refused
}

a_prompt_past_the_context_is_refused() {
  long=
  i=0
  while [ "$i" -lt 300 ]; do
    long="$long the"
    i=$((i + 1))
  done
  generate 1 "$MODEL" "$long"
  said "Error: sampling a continuation: the prompt is 300 tokens, and this model's context holds fewer than 256; observed: prompt: 300 tokens; max_position_embeddings: 256; fix: shorten the prompt below 256 tokens, or use a model with a longer context"
  passed a_prompt_past_the_context_is_refused
}

a_temperature_past_f32_is_refused() {
  run 2 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature NaN --seed 1
  said "Error: sampling a continuation of $MODEL: the logits are scaled by 1/temperature in f32, and 1/NaN is not a number f32 holds (f32's largest is 3.4028235e38), so every scaled logit would be infinite or not a number and no token could be drawn; observed: --temperature NaN; 1/temperature: NaN; fix: give --temperature a number of at least f32's smallest normal number, 1.1754944e-38, or 0 to take the most likely token at every step"
  [ -z "$out" ] || fail "a temperature past f32 was sampled: $out"
  run 2 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 1e-300 --seed 1
  # 1/1e-300 in f64 lies within an ulp of 1e300, as the platform's float division rounds it: that is the hole.
  said "Error: sampling a continuation of $MODEL: the logits are scaled by 1/temperature in f32, and 1/1e-300 is not a number f32 holds (f32's largest is 3.4028235e38), so every scaled logit would be infinite or not a number and no token could be drawn; observed: --temperature 1e-300; 1/temperature: " \
    "; fix: give --temperature a number of at least f32's smallest normal number, 1.1754944e-38, or 0 to take the most likely token at every step"
  [ -z "$out" ] || fail "a temperature past f32 was sampled: $out"
  passed a_temperature_past_f32_is_refused
}

a_vector_without_its_strength_is_refused() {
  run 2 generate --model "$ROOT/no-such-model" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 \
    --vector "$ROOT/calm.json" --vector "$ROOT/calm.json" --strength 1
  said "Error: pairing each --vector with its --strength: every --vector needs its own --strength, and this run gave 2 vector(s) and 1 strength(s); $OWN_NAME assumes no steering scale; observed: --vector given 2 time(s), --strength 1 time(s); fix: give one --strength after each --vector, in the same order"
  passed a_vector_without_its_strength_is_refused
}

a_system_turn_that_cannot_be_read_is_refused() {
  generate 1 "$ROOT/no-such-model" "describe the sea ." --system "$ROOT/absent.txt"
  # The hole is the system's words for the missing file.
  said "Error: reading the system turn $ROOT/absent.txt: nothing is there: no file has the name $ROOT/absent.txt; observed: path: $ROOT/absent.txt (absent); its directory $ROOT; the system answered: " \
    "; fix: name the system turn where it is; \`ls -ln $ROOT\` shows what that directory holds"
  passed a_system_turn_that_cannot_be_read_is_refused
}

an_empty_system_turn_is_refused() {
  printf '  \n' >"$ROOT/blank.txt"
  generate 2 "$ROOT/no-such-model" "describe the sea ." --system "$ROOT/blank.txt"
  said "Error: reading the system turn $ROOT/blank.txt: the file holds no text, so there is no system turn to give the model; observed: --system $ROOT/blank.txt: 3 bytes of whitespace; fix: write the system turn into $ROOT/blank.txt, or leave --system out"
  passed an_empty_system_turn_is_refused
}

answers_under_a_file_are_refused() {
  cp docs/examples/prompts.json "$ROOT/prompts.json"
  run 1 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/prompts.json/answers.json" \
    --max-new-tokens 1 --temperature 0 --seed 1
  # The holes are the file's permission bits and the system's words.
  said "Error: creating the directory of the answers $ROOT/prompts.json/answers.json: the path runs through a file: $ROOT/prompts.json is not a directory, so nothing can be created below it; observed: path: $ROOT/prompts.json/answers.json; $ROOT/prompts.json: a file, $(wc -c <"$ROOT/prompts.json" | tr -d ' ') bytes, mode " \
    ", owner uid $(id -u); no prompt was answered and nothing was written; the system answered: " \
    "; fix: name a path that runs through directories only, or move $ROOT/prompts.json out of the way"
  passed answers_under_a_file_are_refused
}

a_vector_without_its_strength_is_refused
a_system_turn_that_cannot_be_read_is_refused
an_empty_system_turn_is_refused
answers_under_a_file_are_refused
no_new_token_is_refused
a_prompt_past_the_context_is_refused
a_temperature_past_f32_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
