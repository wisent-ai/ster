#!/bin/sh
# Real test that every direction estimator the program's `vector train --method`
# takes trains on the four-layer fixture: the prevention of defect class
# 6afc3749 (a family of plugins has no test that runs each member, so a
# broken member stays unseen; class record A3151C3C). The
# members are not listed here: they are read from the program's own refusal
# of an unknown method, whose observed part names every method it takes
# (`<program>.vector.direction` method-unknown), so a method added to
# src/representation/estimator.rs is trained by this test without anyone
# adding it. A member that draws its direction from a seed says so
# (seed-missing) and is trained again with one; a member that needs a
# shrinkage says so (shrinkage-missing) and is trained again with one. Each
# member writes an artifact that names it and holds one unit vector per
# selected layer.
#
# Usage: tests/steering/vectors/methods.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-methods . "$(dirname "$0")/../../runtime/harness.sh"
PAIRS=docs/examples/pairs.json
# How far a written direction's length may stand from one in f32.
UNIT=0.001

# The --method values the program names when it refuses one it does not take.
run 2 vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/none.json" --layers 1 --method not-a-method
said "error: invalid value 'not-a-method' for '--method <METHOD>': choosing the direction estimator --method not-a-method: unknown training method \"not-a-method\": $OWN_NAME fits a direction by contrastive activation addition (caa), the leading principal direction (pca), a logistic probe (logistic), the median of the pair differences (median) or Fisher's discriminant (lda), or draws a seeded control direction (random), and by nothing else; observed: --method (a request's method) \"not-a-method\"; expected caa, pca, logistic, median, lda, or random; fix: give --method caa, pca, logistic, median, lda or random

For more information, try '--help'."
members=$(printf '%s\n' "$err" | sed -n 's/.*; expected \([^;]*\);.*/\1/p' | sed 's/, or / /; s/,//g')
[ -n "$members" ] || fail "the refusal of an unknown method names no method to expect: $err"
[ ! -e "$ROOT/none.json" ] || fail "a refused method wrote $ROOT/none.json"
passed "the program names its methods: $members"

# train METHOD [FLAG...]: vector train with METHOD at layers 1 and 2; its
# status in $status and its refusal in $ROOT/stderr.
train() {
  method=$1
  shift
  rm -f "$ROOT/$method.json"
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  isolated "$BIN" vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/$method.json" \
    --layers 1,2 --method "$method" "$@" >"$ROOT/stdout" 2>"$ROOT/stderr" </dev/null
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' vector train --method %s %s\nexit: %s\nstderr: %s\n\n' "$method" "$*" "$status" "$(cat "$ROOT/stderr")" >>"$REPORT"
}

every_method_the_program_names_trains_on_the_fixture() {
  for method in $members; do
    train "$method"
    if [ "$status" -eq 2 ] && grep -q "draws its direction from a seed" "$ROOT/stderr"; then
      train "$method" --seed 1
    fi
    if [ "$status" -eq 2 ] && grep -q "lda needs --lda-shrinkage" "$ROOT/stderr"; then
      train "$method" --lda-shrinkage 0.1
    fi
    [ "$status" -eq 0 ] || fail "${OWN_ID} vector train --method $method exited $status: $(cat "$ROOT/stderr")"
    [ "$(jq -r .method "$ROOT/$method.json")" = "$method" ] \
      || fail "--method $method wrote an artifact naming $(jq -r .method "$ROOT/$method.json")"
    [ "$(jq -c '[.vectors[].layer]' "$ROOT/$method.json")" = "[1,2]" ] \
      || fail "--method $method wrote layers $(jq -c '[.vectors[].layer]' "$ROOT/$method.json"), not 1 and 2"
    jq -e --argjson unit "$UNIT" 'all(.vectors[]; ([.values[] | . * .] | add | sqrt) as $n | ($n - 1 | fabs) < $unit)' \
      "$ROOT/$method.json" >/dev/null || fail "--method $method wrote a direction that is not a unit vector"
  done
  passed every_method_the_program_names_trains_on_the_fixture
}

every_method_the_program_names_trains_on_the_fixture
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
