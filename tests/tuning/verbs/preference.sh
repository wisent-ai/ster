#!/bin/sh
# Real test of the program's `tune dpo --loss kto|orpo|simpo` (src/tune/objective/dpo,
# `<program>.tune.objective` loss-setting-missing, loss-setting-unusable,
# loss-setting-unused), through the built binary on the four-layer fixture,
# each loss's first step read against its formula:
#
# - KTO: at the first step the adapters are zero, so the policy is the
#   reference, both log-ratios are 0, the reference point is 0, and one
#   pair's loss is λ_D·σ(0) + λ_U·σ(0) = (λ_D + λ_U) / 2;
# - ORPO with λ = 0 is the chosen side's mean negative log-likelihood, the
#   loss the program's `tune sft` takes on the same prompt and answer;
# - SimPO's first loss over one pair is softplus(γ − β·m) for the margin m
#   of mean log-probabilities, so a run at γ predicts a run at another γ;
# - each run writes an adapter whose sidecar records the loss and its
#   setting, and a setting left out, out of range, or read by another loss is
#   refused before any weight is read.
#
# Usage: tests/tuning/verbs/preference.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=preference
. "$(dirname "$0")/../harness.sh"

# Pairs that state their prompt, as every length-normalized loss needs.
jq '.pairs |= map(. + {prompt: "describe the sea ."})' "$ROOT/pairs.json" >"$ROOT/prompted.json"
# The first of them alone, and the same as an example set for tune sft.
jq '{trait_name, pairs: [.pairs[0]]}' "$ROOT/prompted.json" >"$ROOT/one.json"
jq '{examples: [{prompt: .pairs[0].prompt, completion: .pairs[0].positive}]}' "$ROOT/prompted.json" >"$ROOT/one-example.json"
# One pair, one step: the first loss is that pair's.
ONE="--model $MODEL --pairs $ROOT/one.json --output $ROOT/one/adapter.safetensors --beta 0.1 $TRAIN"

# close A B: A and B are numbers within 0.0001 of each other.
close() {
  jq -n -e --argjson a "$1" --argjson b "$2" '($a - $b | fabs) < 0.0001' >/dev/null
}

kto_starts_at_half_its_two_weights() {
  tune 0 dpo "$DPO" --loss kto --desirable-weight 2 --undesirable-weight 1
  first=$(printf '%s' "$out" | jq .report.first_loss)
  close "$first" 1.5 || fail "KTO's first loss is $first, not (2 + 1) / 2"
  printf '%s' "$out" | jq -e '.report | .loss == "kto" and .desirable_weight == 2 and .undesirable_weight == 1
    and .gamma == null and .lambda == null and .steps == 8' >/dev/null \
    || fail "the KTO report does not record its loss and weights: $out"
  [ "$(jq -cS .train "$ROOT/dpo/adapter.json")" = "$(printf '%s' "$out" | jq -cS .report)" ] \
    || fail "the KTO sidecar's train record differs from the report"
  passed kto_starts_at_half_its_two_weights
}

orpo_without_its_odds_term_is_supervised_fine_tuning() {
  tune 0 dpo "$ONE" --loss orpo --lambda 0
  orpo=$(printf '%s' "$out" | jq .report.first_loss)
  printf '%s' "$out" | jq -e '.report | .loss == "orpo" and .lambda == 0 and .steps == 1' >/dev/null \
    || fail "the ORPO report does not record its loss and lambda: $out"
  tune 0 sft "$SFT" --examples "$ROOT/one-example.json" --output "$ROOT/sft-one/adapter.safetensors"
  sft=$(printf '%s' "$out" | jq .report.first_loss)
  close "$orpo" "$sft" || fail "ORPO at lambda 0 started at $orpo, supervised fine-tuning on the chosen side at $sft"
  passed orpo_without_its_odds_term_is_supervised_fine_tuning
}

simpo_moves_its_first_loss_by_its_margin() {
  tune 0 dpo "$ONE" --loss simpo --gamma 0 --output "$ROOT/simpo0/adapter.safetensors"
  at_zero=$(printf '%s' "$out" | jq .report.first_loss)
  tune 0 dpo "$ONE" --loss simpo --gamma 2 --output "$ROOT/simpo2/adapter.safetensors"
  at_two=$(printf '%s' "$out" | jq .report.first_loss)
  # softplus(x) = L gives x = ln(e^L − 1); the run at γ = 2 is softplus(x + 2).
  predicted=$(jq -n --argjson loss "$at_zero" '((($loss | exp) - 1) | log) as $x | (1 + (($x + 2) | exp)) | log')
  close "$at_two" "$predicted" || fail "SimPO at gamma 2 started at $at_two, its formula from gamma 0 gives $predicted"
  printf '%s' "$out" | jq -e '.report | .loss == "simpo" and .gamma == 2' >/dev/null \
    || fail "the SimPO report does not record its loss and gamma: $out"
  passed simpo_moves_its_first_loss_by_its_margin
}

a_loss_without_its_setting_is_refused() {
  tune 2 dpo "$DPO" --model "$ROOT/absent" --loss simpo
  said "Error: starting direct preference optimization with the simpo loss: the simpo loss needs --gamma, the margin SimPO asks the chosen side to win by, and $OWN_NAME assumes none; observed: --loss simpo without --gamma; fix: give --gamma, such as 0.5"
  unsaid "finding model"
  passed a_loss_without_its_setting_is_refused
}

a_loss_setting_out_of_range_is_refused() {
  tune 2 dpo "$DPO" --model "$ROOT/absent" --loss kto --desirable-weight 0 --undesirable-weight 1
  said "Error: starting direct preference optimization with the kto loss: --desirable-weight 0 is not a finite number above 0, and the kto loss takes no other; observed: --desirable-weight 0; fix: give --desirable-weight such as 1"
  passed a_loss_setting_out_of_range_is_refused
}

a_setting_another_loss_reads_is_refused() {
  tune 2 dpo "$DPO" --model "$ROOT/absent" --loss dpo --gamma 1
  said "Error: starting direct preference optimization with the dpo loss: --gamma is read only by the simpo loss, and the dpo loss would ignore it; observed: --loss dpo --gamma 1; fix: leave --gamma out, or train with --loss simpo"
  passed a_setting_another_loss_reads_is_refused
}

orpo_on_pairs_without_a_prompt_is_refused() {
  tune 1 dpo "$DPO" --loss orpo --lambda 0.1 --output "$ROOT/bare/adapter.safetensors"
  said "Error: starting direct preference optimization with the orpo loss: orpo divides each side's log-probability by the number of completion tokens, and pair 0 states no prompt, so which of its tokens are the completion is unknown: a question written into both sides would be counted as completion and shrink the margin by its length; observed: 8 of 8 pairs have no prompt field, the first pair 0; fix: give every pair a \"prompt\" field holding the text both sides answer and write only the answers as positive and negative, or train these pairs with --loss dpo"
  [ ! -e "$ROOT/bare/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed orpo_on_pairs_without_a_prompt_is_refused
}

DPO="--model $MODEL --pairs $ROOT/prompted.json --output $ROOT/dpo/adapter.safetensors --beta 0.1 $TRAIN"
kto_starts_at_half_its_two_weights
orpo_without_its_odds_term_is_supervised_fine_tuning
simpo_moves_its_first_loss_by_its_margin
a_loss_without_its_setting_is_refused
a_loss_setting_out_of_range_is_refused
a_setting_another_loss_reads_is_refused
DPO="--model $MODEL --pairs $ROOT/pairs.json --output $ROOT/dpo/adapter.safetensors --beta 0.1 $TRAIN"
orpo_on_pairs_without_a_prompt_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
