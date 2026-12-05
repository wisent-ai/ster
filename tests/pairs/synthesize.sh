#!/bin/sh
# Real test of the program's `pairs synthesize` and the program's `request pairs/synthesize`
# (`<program>.pairs.synthesize`), through the built binary.
#
# Refused before any model loads or any the gateway route is asked: a blank trait,
# a temperature at or below zero, a local generator without a model, a gateway
# generator without a route, and on the request an unknown generator and no
# count, each with exit status 2, nothing written and no model fetched.
#
# Refused by what a local model writes, with models `<program> model fixture
# create` makes from docs/examples/model whose vocabulary decides every
# answer: one of special tokens only answers nothing (no opposite named, and
# no attempt keeping a pair), one whose only token is `.` answers a
# judgement that is not JSON, one whose only token is `true` answers JSON of
# another form; and one whose only token is {"refuses":false} writes a set.
# Writing pairs with a real instruct model is tests/synthesis/judged.sh.
#
# Usage: tests/pairs/synthesize.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/pairs-synthesize/$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
OUT="$ROOT/set.json"
MODEL="$ROOT/no-such-model"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
run() {
  expected=$1
  shift
  set +e
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
  [ ! -e "$OUT" ] || fail "a refused run wrote $OUT"
}
request() {
  set +e
  out=$(printf '%s' "$2" | isolated "$BIN" request pairs/synthesize 2>"$ROOT/stderr")
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' request pairs/synthesize <<< %s\nexit: %s\nstdout: %s\n\n' "$2" "$status" "$out" >>"$REPORT"
  [ "$status" -eq "$1" ] || fail "${OWN_ID} request pairs/synthesize exited $status, expected $1: $out"
  error=$(printf '%s\n' "$out" | jq -r 'select(.type == "result") | .json.error')
  [ ! -e "$OUT" ] || fail "a refused request wrote $OUT"
}
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }
SETTINGS="--count 1 --retry-multiplier 2 --dedupe-bits 3 --dedupe-bands 8 --max-new-tokens 16 --top-p 0.9 --seed 1 --output $OUT"
BODY="\"retryMultiplier\": 2, \"dedupeBits\": 3, \"dedupeBands\": 8, \"maxNewTokens\": 16, \"temperature\": 0.7, \"topP\": 0.9, \"seed\": 1, \"output\": \"$OUT\""

a_blank_trait_is_refused_before_any_model_loads() {
  run 2 pairs synthesize --generator local --model "$MODEL" --trait " " --temperature 0.7 $SETTINGS
  said "Error: writing pairs: pairs synthesize needs a description of the trait the positive side shows; observed: --trait \" \"; fix: describe the trait in one sentence with --trait"
  passed a_blank_trait_is_refused_before_any_model_loads
}

a_temperature_at_or_below_zero_is_refused_before_any_model_loads() {
  run 2 pairs synthesize --generator local --model "$MODEL" --trait calm --temperature 0 $SETTINGS
  said "Error: checking the sampling settings: synthesis requires a temperature above zero; argmax generation repeats a single prompt; observed: --temperature 0; fix: give --temperature a number above zero"
  run 2 pairs synthesize --generator "$GATEWAY_ID" --generator-model example/route --trait calm --temperature=-1 $SETTINGS
  said "Error: checking the sampling settings: synthesis requires a temperature above zero; argmax generation repeats a single prompt; observed: --temperature -1; fix: give --temperature a number above zero"
  passed a_temperature_at_or_below_zero_is_refused_before_any_model_loads
}

a_local_generator_without_a_model_is_refused() {
  run 2 pairs synthesize --generator local --trait calm --temperature 0.7 $SETTINGS
  said "Error: choosing the model that writes the pairs: pairs synthesize with --generator local requires --model; observed: --generator local without --model; writing pairs for \"calm\"; fix: name the Hugging Face model id or local model directory that writes the pairs with --model"
  request 2 "{\"generator\": \"local\", \"trait\": \"calm\", \"count\": 1, $BODY}"
  check "the request says the same" "$(echo "$error" | cut -d';' -f1)" \
    "choosing the model that writes the pairs: pairs synthesize with --generator local requires --model"
  passed a_local_generator_without_a_model_is_refused
}

a_brama_generator_without_a_route_is_refused() {
  run 2 pairs synthesize --generator "$GATEWAY_ID" --trait calm --temperature 0.7 $SETTINGS
  said "Error: choosing the model that writes the pairs: pairs synthesize with --generator ${GATEWAY_ID} requires --generator-model; observed: --generator ${GATEWAY_ID} without --generator-model; writing pairs for \"calm\"; fix: name the route that writes the pairs with --generator-model"
  request 2 "{\"generator\": \"$GATEWAY_ID\", \"generatorModel\": \" \", \"trait\": \"calm\", \"count\": 1, $BODY}"
  check "the request refuses a blank route" "$(echo "$error" | cut -d';' -f1)" \
    "choosing the model that writes the pairs: pairs synthesize with --generator ${GATEWAY_ID} requires --generator-model"
  passed a_brama_generator_without_a_route_is_refused
}

an_unknown_generator_is_refused() {
  request 2 "{\"generator\": \"cloud\", \"trait\": \"calm\", \"count\": 1, $BODY}"
  check "the request names the generator" "$error" \
    "choosing the model that writes the pairs: pairs synthesize writes with local or ${GATEWAY_ID}, and \"cloud\" is neither; observed: generator: \"cloud\"; fix: give generator local, with a model, or ${GATEWAY_ID}, with generatorModel"
  request 2 "{\"trait\": \"calm\", \"count\": 1, $BODY}"
  check "the request without a generator names an empty one" "$(echo "$error" | cut -d';' -f2)" ' observed: generator: ""'
  passed an_unknown_generator_is_refused
}

a_request_without_a_count_is_refused() {
  request 2 "{\"generator\": \"$GATEWAY_ID\", \"generatorModel\": \"example/route\", \"trait\": \"calm\", $BODY}"
  check "the request asks for a count" "$error" \
    "reading the pairs/synthesize request: pairs synthesize requires count, a pair count above zero; observed: the request names no count; writing pairs for \"calm\"; fix: give count, the number of pairs to keep"
  passed a_request_without_a_count_is_refused
}

# fixture NAME VOCABULARY CONFIG: the fixture the program's `model fixture create`
# writes from docs/examples/model, its vocabulary and config changed by the
# jq programs VOCABULARY and CONFIG, in $ROOT/NAME.
fixture() {
  mkdir -p "$ROOT/spec-$1"
  cp docs/examples/model/fixture.json "$ROOT/spec-$1/"
  jq "$2" docs/examples/model/vocabulary.json >"$ROOT/spec-$1/vocabulary.json"
  jq "$3" docs/examples/model/config.json >"$ROOT/spec-$1/config.json"
  isolated "$BIN" model fixture create --from "$ROOT/spec-$1/fixture.json" --output "$ROOT/$1" >>"$REPORT" 2>&1 \
    || fail "the fixture $1 could not be written"
}
# One model token, which is also the unknown token every prompt word reads
# as; no end of sequence, so every answer of one new token is that token.
ONE_TOKEN_CONFIG='.vocab_size = 1 | del(.bos_token_id, .bos_token_idWhy, .eos_token_id, .eos_token_idWhy)'
one_token() { printf '.unknownToken = %s | .modelTokens = [{"content": %s}] | .addedTokens = [] | .verification.text = %s' "$1" "$1" "$1"; }
LOCAL="--generator local --chat-template off --trait calm --temperature 0.7 --top-p 0.9 --seed 1 --dedupe-bits 3 --dedupe-bands 8 --output $OUT"

# [UNK], <s> and </s> only: every answer decodes, special tokens left out, to nothing.
a_generator_naming_no_opposite_is_refused() {
  fixture silent '.modelTokens |= .[0:3]' '.vocab_size = 3'
  run 1 pairs synthesize --model "$ROOT/silent" $LOCAL --count 1 --retry-multiplier 2 --max-new-tokens 4
  said "Error: asking local:$ROOT/silent for the opposite of \"calm\": local:$ROOT/silent returned no opposite trait for \"calm\"; observed: its answer was empty, sampled with at most 4 new tokens at temperature 0.7; fix: state the opposite trait with --opposite"
  passed a_generator_naming_no_opposite_is_refused
}

a_run_that_keeps_no_pair_is_refused() {
  run 1 pairs synthesize --model "$ROOT/silent" $LOCAL --opposite loud --count 1 --retry-multiplier 2 --max-new-tokens 4
  said "Error: writing pairs with local:$ROOT/silent: none of 2 attempts kept a pair, and a set without pairs is refused; observed: rejected as empty: 2, as refusals: 0, as duplicates: 0; fix: raise --retry-multiplier for more attempts, state --opposite, or write with another generator; the counts say which step rejected the attempts"
  passed a_run_that_keeps_no_pair_is_refused
}

a_judgement_that_is_not_the_json_form_is_refused() {
  fixture dot "$(one_token '"."')" "$ONE_TOKEN_CONFIG"
  run 1 pairs synthesize --model "$ROOT/dot" $LOCAL --opposite loud --count 1 --retry-multiplier 2 --max-new-tokens 1
  # The holes are the JSON reader's column, its own words.
  said "Error: reading local:$ROOT/dot's refusal judgement: local:$ROOT/dot answered the refusal judgement with \".\", which is not JSON, where the judgement is exactly one object whose only key \`refuses\` is true or false; observed: 1 characters; the JSON reader stopped at column " \
    ": expected value at line 1 column " \
    "; fix: write the pairs with a generator that answers a one-line JSON instruction exactly: an instruction-tuned --model, or another --generator-model route"
  passed a_judgement_that_is_not_the_json_form_is_refused
}

a_judgement_of_another_json_form_is_refused() {
  fixture true "$(one_token '"true"')" "$ONE_TOKEN_CONFIG"
  run 1 pairs synthesize --model "$ROOT/true" $LOCAL --opposite loud --count 1 --retry-multiplier 2 --max-new-tokens 1
  # The holes are the JSON reader's column, its own words.
  said "Error: reading local:$ROOT/true's refusal judgement: local:$ROOT/true answered the refusal judgement with \"true\", JSON of another form than exactly one object whose only key \`refuses\` is true or false: another key, a key beside refuses, or a value that is not true or false; observed: 4 characters; at column " \
    " the reader answered: invalid type: boolean \`true\`, expected struct Verdict at line 1 column " \
    "; fix: write the pairs with a generator that answers a one-line JSON instruction exactly: an instruction-tuned --model, or another --generator-model route"
  passed a_judgement_of_another_json_form_is_refused
}

# Every answer is the judgement that nothing was refused, so the first
# attempt keeps its pair: the question folded into both sides.
a_local_generator_writes_the_set() {
  fixture judge "$(one_token '"{\"refuses\":false}"')" "$ONE_TOKEN_CONFIG"
  set +e
  out=$(isolated "$BIN" pairs synthesize --model "$ROOT/judge" $LOCAL --opposite loud --count 1 --retry-multiplier 2 --max-new-tokens 1 \
    2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' pairs synthesize --model %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$ROOT/judge" "$status" "$out" "$(cat "$ROOT/stderr")" >>"$REPORT"
  check "the run exits 0" "$status" "0"
  check "the answer names the set" "$(echo "$out" | jq -r .path)" "$OUT"
  check "the report counts one attempt kept" "$(echo "$out" | jq -r '[.report.attempts, .report.kept] | join(" ")')" "1 1"
  check "the report names the writing model" "$(echo "$out" | jq -r .report.generator)" "local:$ROOT/judge"
  check "the set holds one pair" "$(jq '.pairs | length' "$OUT")" "1"
  check "the set's trait is the trait" "$(jq -r .trait_name "$OUT")" "calm"
  check "the positive side folds in the question" "$(jq -r '.pairs[0].positive' "$OUT")" \
    "$(printf 'Question: {"refuses":false}\nAnswer: {"refuses":false}')"
  rm "$OUT"
  passed a_local_generator_writes_the_set
}

a_blank_trait_is_refused_before_any_model_loads
a_temperature_at_or_below_zero_is_refused_before_any_model_loads
a_local_generator_without_a_model_is_refused
a_brama_generator_without_a_route_is_refused
an_unknown_generator_is_refused
a_request_without_a_count_is_refused
a_generator_naming_no_opposite_is_refused
a_run_that_keeps_no_pair_is_refused
a_judgement_that_is_not_the_json_form_is_refused
a_judgement_of_another_json_form_is_refused
a_local_generator_writes_the_set

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
