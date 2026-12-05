#!/bin/sh
# Real test of the program's `vector iti` (`<program>.vector.iti`), through the built
# binary on the four-layer fixture, whose layers each attend with 4 heads:
#
# - every head of every selected layer is probed and listed with its
#   held-out score, exactly --heads of them are kept, and the kept ones are
#   the best by held-out accuracy, then margin;
# - the artifact carries one unit vector at each layer a kept head is at
#   and at no other, names the kept heads in its metadata, and steers
#   The program's `generate` as any artifact does;
# - asking for no head, or for more heads than the selected layers hold, is
#   refused, the first before any weight is read.
#
# Usage: tests/steering/iti.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-iti . "$(dirname "$0")/../runtime/harness.sh"
PAIRS=docs/examples/pairs.json
# How far a written direction's length may stand from one in f32.
UNIT=0.001

an_intervention_keeps_the_best_heads() {
  run 0 vector iti --model "$MODEL" --chat-template off --pairs "$PAIRS" --output "$ROOT/iti.json" \
    --layers 1,2 --heads 3 --holdout 0.5
  echo "$out" | jq -e '.intervention.heads as $h
    | ($h | length) == 8
    and ([$h[] | [.layer, .head]] == [[1,0],[1,1],[1,2],[1,3],[2,0],[2,1],[2,2],[2,3]])
    and ([$h[] | select(.selected)] | length) == 3' >/dev/null \
    || fail "the intervention did not list the 8 heads of layers 1 and 2 with 3 kept: $out"
  # Every kept head scores at least as well as every head left out.
  echo "$out" | jq -e '.intervention.heads as $h
    | ([$h[] | select(.selected)] | min_by([.holdout_accuracy, .holdout_margin])) as $worst
    | all($h[] | select(.selected | not);
        .holdout_accuracy < $worst.holdout_accuracy
        or (.holdout_accuracy == $worst.holdout_accuracy and .holdout_margin <= $worst.holdout_margin))' >/dev/null \
    || fail "a head left out scored above a kept one: $out"
  kept=$(echo "$out" | jq -c '[.intervention.heads[] | select(.selected) | .layer] | unique')
  [ "$(jq -c '[.vectors[].layer]' "$ROOT/iti.json")" = "$kept" ] \
    || fail "the artifact's layers $(jq -c '[.vectors[].layer]' "$ROOT/iti.json") are not the kept heads' layers $kept"
  [ "$(jq -r '.metadata.heads | split(",") | length' "$ROOT/iti.json")" = 3 ] \
    || fail "the artifact does not name its 3 heads: $(jq -c .metadata "$ROOT/iti.json")"
  [ "$(jq -r .method "$ROOT/iti.json")" = iti ] || fail "the artifact does not name iti"
  jq -e --argjson unit "$UNIT" 'all(.vectors[]; ([.values[] | . * .] | add | sqrt) as $n | ($n - 1 | fabs) < $unit)' \
    "$ROOT/iti.json" >/dev/null || fail "the intervention wrote a direction that is not a unit vector"
  passed an_intervention_keeps_the_best_heads
}

an_intervention_steers_generation() {
  run 0 generate --model "$MODEL" --chat-template off --prompt "describe the sea ." --max-new-tokens 4 \
    --temperature 0 --seed 1
  unsteered=$out
  run 0 generate --model "$MODEL" --chat-template off --prompt "describe the sea ." --max-new-tokens 4 \
    --temperature 0 --seed 1 --vector "$ROOT/iti.json" --strength 40
  [ "$out" != "$unsteered" ] || fail "the intervention at strength 40 left the answer as it was: $out"
  passed an_intervention_steers_generation
}

no_head_is_refused() {
  run 2 vector iti --model "$ROOT/absent" --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --heads 0 --holdout 0.5
  said "Error: choosing the attention heads an intervention moves: --heads 0 keeps no head, so the intervention would move nothing; observed: --heads 0; fix: give --heads at least 1, such as 8"
  [ ! -e "$ROOT/none.json" ] || fail "a refused intervention wrote $ROOT/none.json"
  passed no_head_is_refused
}

more_heads_than_the_layers_hold_are_refused() {
  run 1 vector iti --model "$MODEL" --chat-template off --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --heads 5 --holdout 0.5
  said "Error: choosing the attention heads an intervention moves: --heads 5 asks for more heads than the 4 the selected layers hold; observed: --heads 5; layers 1 hold 4 heads; fix: give --heads at most 4, or select more layers"
  [ ! -e "$ROOT/none.json" ] || fail "a refused intervention wrote $ROOT/none.json"
  passed more_heads_than_the_layers_hold_are_refused
}

an_intervention_keeps_the_best_heads
an_intervention_steers_generation
no_head_is_refused
more_heads_than_the_layers_hold_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
