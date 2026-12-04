#!/bin/sh
# Real test of how a steering artifact fails (`<program>.steering.artifact`),
# through `<program> vector inspect` and `<program> vector train`. One real artifact
# is trained on the four-layer fixture; each test writes a copy of it
# through jq that is wrong in one way, or names a path that cannot be read
# or written.
#
# Usage: tests/steering/artifact.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/steering/artifact-$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"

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
  # grep exits 1 when every line was a wait line; any other failure stops the run.
  err=$(grep -v '^czekam\|^koniec czekania\|^blad czekania' "$ROOT/stderr" || [ $? -eq 1 ])  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/grep.html
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# rewritten NAME JQ: the trained artifact through JQ, at $ROOT/NAME.json.
rewritten() {
  ARTIFACT="$ROOT/$1.json"
  jq "$2" "$TRAINED" >"$ARTIFACT"
}
inspect() {
  run "$1" vector inspect "$ARTIFACT"
}

cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json docs/examples/pairs.json "$ROOT/"
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$ROOT/base" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
TRAINED="$ROOT/calm.json"
run 0 vector train --model "$ROOT/base" --pairs "$ROOT/pairs.json" --output "$TRAINED" --layers 1
ARTIFACT="$TRAINED"
inspect 0
passed "a trained artifact is read back"

a_missing_artifact_is_refused() {
  ARTIFACT="$ROOT/absent.json"
  inspect 1
  # The hole is the system's words for the missing file.
  said "Error: reading steering artifact $ARTIFACT: no file is there: nothing at $ARTIFACT is the steering artifact named; observed: path: $ARTIFACT (absent); its directory $ROOT; the system answered: " \
    "; fix: name the JSON file $OWN_PROGRAM vector train or $OWN_PROGRAM tune bipo wrote; \`ls -ln $ROOT\` shows what that directory holds"
  passed a_missing_artifact_is_refused
}

an_unreadable_artifact_is_refused() {
  rewritten closed '.'
  chmod 000 "$ARTIFACT"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  inspect 1
  chmod 644 "$ARTIFACT"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  # The hole is the system's words for the read it refused.
  said "Error: reading the steering artifact $ARTIFACT: this account may not read it: the file's permission bits or owner keep this account out; observed: path: $ARTIFACT (a file, $(wc -c <"$ARTIFACT" | tr -d ' ') bytes, mode 000, owner uid $(id -u)); the system answered: " \
    "; fix: give this account read access to $ARTIFACT (\`chmod u+r $ARTIFACT\` as its owner), or name a copy it may read"
  passed an_unreadable_artifact_is_refused
}

an_adapter_sidecar_given_as_a_vector_is_refused() {
  ARTIFACT="$ROOT/sidecar.json"
  printf '%s' '{"rank": 2, "targets": ["query"]}' >"$ARTIFACT"
  inspect 2
  said "Error: reading steering artifact $ARTIFACT: $ARTIFACT is a LoRA adapter sidecar, not a steering artifact: it carries rank and targets where a steering artifact carries trait_name and vectors; observed: $ARTIFACT: an adapter sidecar; fix: pass a steering artifact with --vector and a LoRA adapter with --adapter"
  passed an_adapter_sidecar_given_as_a_vector_is_refused
}

a_file_that_is_not_an_artifact_is_refused() {
  ARTIFACT="$ROOT/nope.json"
  echo nope >"$ARTIFACT"
  inspect 1
  # The holes are the file's permission bits and the JSON reader's place and words.
  said "Error: reading the steering artifact $ARTIFACT: it is not JSON, and the steering artifact is the JSON \`$OWN_PROGRAM vector train\` or \`$OWN_PROGRAM tune bipo\` writes: it is another kind of file, or one broken by hand; observed: path: $ARTIFACT (a file, 5 bytes, mode " \
    ", owner uid $(id -u)); the JSON reader stopped at line 1, column " \
    "; fix: name the steering artifact, which is the JSON \`$OWN_PROGRAM vector train\` or \`$OWN_PROGRAM tune bipo\` writes, or repair the JSON of $ARTIFACT at line 1, column " ""
  passed a_file_that_is_not_an_artifact_is_refused
}

an_artifact_of_another_schema_is_refused() {
  rewritten schema '.schema_version = 2'
  inspect 1
  said "Error: checking the calm steering artifact: artifact schema 2 is unsupported; this $OWN_NAME build reads schema 1; observed: schema_version: 2; fix: read it with the $OWN_NAME release that wrote it, or train the vector again with this one"
  passed an_artifact_of_another_schema_is_refused
}

an_artifact_of_another_product_is_refused() {
  rewritten product '.product = "other"'
  inspect 1
  said "Error: checking the calm steering artifact: the artifact belongs to product \"other\", not $OWN_NAME; observed: product: \"other\"; fix: read it with the product that wrote it; $OWN_NAME reads the vectors $OWN_PROGRAM vector train writes"
  passed an_artifact_of_another_product_is_refused
}

an_artifact_without_vectors_is_refused() {
  rewritten empty '.vectors = []'
  inspect 1
  said "Error: checking the calm steering artifact: the artifact holds no steering vector to add; observed: hidden_size: 64; vectors: 0; fix: train the vector again with $OWN_PROGRAM vector train; an artifact carries one vector per layer it steers"
  passed an_artifact_without_vectors_is_refused
}

a_vector_of_another_width_is_refused() {
  rewritten narrow '.vectors[0].values = .vectors[0].values[:32]'
  inspect 1
  said "Error: checking the calm steering artifact: the vector at layer 1 holds 32 values where the artifact's hidden_size is 64; observed: layer 1: 32 values; fix: use the artifact $OWN_PROGRAM vector train wrote, unedited"
  passed a_vector_of_another_width_is_refused
}

# 1e39 is past the largest f32, so it is read as infinity.
a_vector_that_is_not_finite_is_refused() {
  rewritten infinite '.vectors[0].values[0] = 1e39'
  inspect 1
  said "Error: checking the calm steering artifact: the vector at layer 1 holds a value that is not finite, which would carry NaN through every steered forward pass; observed: layer 1; fix: train the vector again; a run that diverged writes values that are not finite"
  passed a_vector_that_is_not_finite_is_refused
}

an_output_under_a_file_is_refused() {
  run 1 vector train --model "$ROOT/base" --pairs "$ROOT/pairs.json" --output "$ROOT/pairs.json/calm.json" --layers 1
  # The holes are the file's permission bits and the system's words.
  said "Error: creating the directory of the steering artifact $ROOT/pairs.json/calm.json: the path runs through a file: $ROOT/pairs.json is not a directory, so nothing can be created below it; observed: path: $ROOT/pairs.json/calm.json; $ROOT/pairs.json: a file, $(wc -c <"$ROOT/pairs.json" | tr -d ' ') bytes, mode " \
    ", owner uid $(id -u); no artifact was written there; the system answered: " \
    "; fix: name a path that runs through directories only, or move $ROOT/pairs.json out of the way"
  passed an_output_under_a_file_is_refused
}

a_missing_artifact_is_refused
an_unreadable_artifact_is_refused
an_adapter_sidecar_given_as_a_vector_is_refused
a_file_that_is_not_an_artifact_is_refused
an_artifact_of_another_schema_is_refused
an_artifact_of_another_product_is_refused
an_artifact_without_vectors_is_refused
a_vector_of_another_width_is_refused
a_vector_that_is_not_finite_is_refused
an_output_under_a_file_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
