#!/bin/sh
# Real test of the estimators' settings and the two estimators beside them
# (`<program>.vector.direction` setting-invalid, shrinkage-missing), through `<program>
# vector train` and `vector optimize` on the four-layer fixture:
#
# - every setting a fit used is recorded in the artifact, at its stated
#   default when the flag is left out, so a run without the flags fits as
#   every release before them did: an artifact fitted with the defaults
#   named is the one fitted without them;
# - a setting that changes the fit changes the direction;
# - median, the per-coordinate median of the pair differences, equals caa
#   (their mean) over one pair, whose one difference is both;
# - lda is refused without a shrinkage, and optimize ranks it only with one;
# - a setting no fit runs with is refused before any weight is read.
#
# Usage: tests/steering/vectors/settings.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-settings . "$(dirname "$0")/../../runtime/harness.sh"
PAIRS=docs/examples/pairs.json

# train NAME ARGS...: vector train at layer 1 writing $ROOT/NAME.json.
train() {
  name=$1
  shift
  run 0 vector train --model "$MODEL" --chat-template off --pairs "$PAIRS" --output "$ROOT/$name.json" --layers 1 "$@"
}

defaults_are_stated_and_recorded() {
  train plain --method logistic
  train named --method logistic --logistic-steps 300 --logistic-learning-rate 0.1 --logistic-l2 0.0001
  [ "$(jq -c .vectors "$ROOT/plain.json")" = "$(jq -c .vectors "$ROOT/named.json")" ] \
    || fail "the logistic defaults named fit another direction than the defaults left out"
  jq -e '.metadata.logistic_steps == "300" and .metadata.logistic_learning_rate == "0.1"
    and .metadata.logistic_l2 == "0.0001" and .metadata.position == "last"' "$ROOT/plain.json" >/dev/null \
    || fail "the artifact does not record the settings its fit used: $(jq -c .metadata "$ROOT/plain.json")"
  train pca --method pca
  [ "$(jq -r .metadata.pca_iterations "$ROOT/pca.json")" = 64 ] \
    || fail "a pca artifact does not record its 64 iterations: $(jq -c .metadata "$ROOT/pca.json")"
  passed defaults_are_stated_and_recorded
}

a_setting_changes_the_fit() {
  train short --method logistic --logistic-steps 1
  [ "$(jq -c '.vectors[0].values' "$ROOT/short.json")" != "$(jq -c '.vectors[0].values' "$ROOT/plain.json")" ] \
    || fail "one logistic step fitted the direction three hundred did"
  [ "$(jq -r .metadata.logistic_steps "$ROOT/short.json")" = 1 ] || fail "the artifact does not record one step"
  passed a_setting_changes_the_fit
}

median_of_one_difference_is_caa() {
  jq '{trait_name, pairs: [.pairs[0]]}' "$PAIRS" >"$ROOT/one.json"
  run 0 vector train --model "$MODEL" --chat-template off --pairs "$ROOT/one.json" --output "$ROOT/caa.json" --layers 1,2 --method caa
  run 0 vector train --model "$MODEL" --chat-template off --pairs "$ROOT/one.json" --output "$ROOT/median.json" --layers 1,2 --method median
  [ "$(jq -c '[.vectors[].values]' "$ROOT/caa.json")" = "$(jq -c '[.vectors[].values]' "$ROOT/median.json")" ] \
    || fail "median over one pair's difference is not caa over it"
  [ "$(jq -r .method "$ROOT/median.json")" = median ] || fail "the artifact does not name median"
  passed median_of_one_difference_is_caa
}

lda_without_a_shrinkage_is_refused() {
  run 2 vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --method lda
  said "Error: choosing the direction estimator --method lda: lda needs --lda-shrinkage, the weight of the identity added to the covariance it inverts, and $OWN_NAME assumes none; observed: --method lda without --lda-shrinkage (a request's ldaShrinkage); fix: give --lda-shrinkage, a number above 0 such as 0.1"
  [ ! -e "$ROOT/none.json" ] || fail "a refused lda wrote $ROOT/none.json"
  train lda --method lda --lda-shrinkage 0.5
  [ "$(jq -r .metadata.lda_shrinkage "$ROOT/lda.json")" = 0.5 ] || fail "the artifact does not record its shrinkage"
  passed lda_without_a_shrinkage_is_refused
}

optimize_ranks_lda_only_with_a_shrinkage() {
  run 0 vector optimize --model "$MODEL" --chat-template off --pairs "$PAIRS" --output "$ROOT/a.json" --layers 1 --holdout 0.5
  [ "$(echo "$out" | jq -c '[.selection.candidates[].method]')" = '["caa","pca","logistic","median"]' ] \
    || fail "optimize without a shrinkage ranked other methods than caa, pca, logistic and median: $out"
  run 0 vector optimize --model "$MODEL" --chat-template off --pairs "$PAIRS" --output "$ROOT/b.json" --layers 1 --holdout 0.5 --lda-shrinkage 0.5
  [ "$(echo "$out" | jq -c '[.selection.candidates[].method]')" = '["caa","pca","logistic","median","lda"]' ] \
    || fail "optimize with a shrinkage did not rank lda last: $out"
  passed optimize_ranks_lda_only_with_a_shrinkage
}

a_setting_no_fit_runs_with_is_refused() {
  run 2 vector train --model "$ROOT/absent" --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --method pca --pca-iterations 0
  said "Error: reading the estimator setting --pca-iterations: --pca-iterations must be a whole number of at least 1, and no fit runs with 0; observed: --pca-iterations 0; fix: give --pca-iterations a whole number of at least 1, or leave it out to fit with its stated default"
  run 2 vector train --model "$ROOT/absent" --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --method logistic --logistic-learning-rate -1
  said "Error: reading the estimator setting --logistic-learning-rate: --logistic-learning-rate must be a finite number above 0, and no fit runs with -1; observed: --logistic-learning-rate -1; fix: give --logistic-learning-rate a finite number above 0, or leave it out to fit with its stated default"
  run 2 vector train --model "$ROOT/absent" --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --method lda --lda-shrinkage 0
  said "Error: reading the estimator setting --lda-shrinkage: --lda-shrinkage must be a finite number above 0, and no fit runs with 0; observed: --lda-shrinkage 0; fix: give --lda-shrinkage a finite number above 0, or leave it out to fit with its stated default"
  passed a_setting_no_fit_runs_with_is_refused
}

defaults_are_stated_and_recorded
a_setting_changes_the_fit
median_of_one_difference_is_caa
lda_without_a_shrinkage_is_refused
optimize_ranks_lda_only_with_a_shrinkage
a_setting_no_fit_runs_with_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
