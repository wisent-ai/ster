# shellcheck shell=sh
# What every real test under tests/tuning/ shares: the binary, the run's own
# directory and home under target/real-tests/tuning/, the report each
# command, its exit status and its output are written to, the four-layer
# Llama fixture `<program> model fixture create` writes from
# docs/examples/model/fixture.json, and the checks a test makes of a
# refusal. Every command runs under tests/support/isolated.sh's `isolated`:
# nothing outside the run's directory is read or written, HOME, TMPDIR,
# XDG_DATA_HOME (the workspace), XDG_STATE_HOME and HF_HOME are folders of
# it, and the authority a run sends its checkpoints to and a resume fetches
# them from is the one installed on this host, with an empty configuration
# of the run's own and its objects under $AUTHORITY_STORE
# (`<authority>://<namespace>/<key>` is $AUTHORITY_STORE/ecosystem/<namespace>/<key>).
#
# A test lives one folder below tests/tuning/, names its area and sources
# this file:
#   AREA=settings . "$(dirname "$0")/../harness.sh"
# BINARY selects the binary, default .build/kompilator/debug/<program>.
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/tuning/$AREA-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
command -v "$AUTHORITY_PROGRAM" >/dev/null \
  || { echo "FAIL: $AUTHORITY_NAME is not installed on this host: a run sends its checkpoints through it" | tee -a "$REPORT" >&2; exit 1; }
# USER: the account the onboarding runtime counts a finished run for: a
# fictional one, never the operator's (wisent-onboarding-client refuses none).
export HF_HOME="$ROOT/home/huggingface" XDG_DATA_HOME="$ROOT/home/data" XDG_STATE_HOME="$ROOT/home/state" \
  USER=example-person
# The authority's local store, where `<authority>://<namespace>/<key>` lies.
AUTHORITY_OBJECTS="$AUTHORITY_STORE/ecosystem"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# run EXPECTED ARGS...: <program> ARGS, its output in $out and $err, its status
# required to be EXPECTED.
run() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: the program's standard error, its wait lines left out, is the
# PARTs with one hole between each two (`holed`); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
# unsaid TEXT: the refusal does not say TEXT, such as a sign the model was
# loaded before a setting was checked.
unsaid() {
  case "$err" in
    *"$1"*) fail "did not expect '$1' in the refusal, got: $err" ;;
    *) ;;
  esac
}
passed() { echo "ok: $1" >>"$REPORT"; }

# merged DEFAULTS FLAG VALUE...: the flag-value pairs of DEFAULTS whose flag
# the arguments after it do not name. Values hold no spaces.
merged() {
  defaults=$1
  shift
  given=" $* "
  kept=
  # shellcheck disable=SC2086
  set -- $defaults
  while [ $# -gt 1 ]; do
    case "$given" in *" $1 "*) ;; *) kept="$kept $1 $2" ;; esac
    shift 2
  done
  echo "$kept"
}
# tune EXPECTED COMMAND DEFAULTS [FLAG VALUE]...: <program> tune COMMAND with
# DEFAULTS, each flag given after them replacing its default.
tune() {
  expected=$1
  command=$2
  defaults=$3
  shift 3
  # shellcheck disable=SC2046
  run "$expected" tune "$command" $(merged "$defaults" "$@") "$@"
}

# The fixture every run trains on, and the inputs the runs read.
MODEL="$ROOT/base"
cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json "$ROOT/"
# Setup: the fixture every tuning test trains on.
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$MODEL" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
cp docs/examples/tuning/examples.json "$ROOT/examples.json"
cp docs/examples/tuning/grpo-prompts.json "$ROOT/prompts.json"
cp docs/examples/pairs.json "$ROOT/pairs.json"
TRAIN="--rank 2 --alpha 4 --targets query,value --layers all --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 --max-sequence 64 --batch-size 1 --seed 1"
SFT="--model $MODEL --examples $ROOT/examples.json --output $ROOT/sft/adapter.safetensors $TRAIN"
DPO="--model $MODEL --pairs $ROOT/pairs.json --output $ROOT/dpo/adapter.safetensors --beta 0.1 $TRAIN"
REWARD="--model $MODEL --pairs $ROOT/pairs.json --output $ROOT/reward/adapter.safetensors $TRAIN"
BIPO="--model $MODEL --pairs $ROOT/pairs.json --output $ROOT/bipo/vector.json --layer 1 --strength 1 --beta 0.1 --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 --max-sequence 64 --batch-size 1 --seed 1"
GRPO="--model $MODEL --prompts $ROOT/prompts.json --output $ROOT/grpo/adapter.safetensors --reward length --group 2 --turns 1 --rollout-batch 2 --kv-block-tokens 8 --kv-blocks 32 --iterations 1 --beta 0 --rank 2 --alpha 4 --targets query,value --layers all --learning-rate 0.001 --accumulation 1 --warmup-steps 0 --max-new-tokens 2 --temperature 1 --top-p 1 --max-sequence 64 --seed 1"

# le64 N: N as eight little-endian bytes, the length that opens a
# safetensors file.
le64() {
  n=$1
  i=0
  while [ "$i" -lt 8 ]; do
    # shellcheck disable=SC2059
    printf "\\$(printf '%03o' $((n % 256)))"
    n=$((n / 256))
    i=$((i + 1))
  done
}
# safetensors OUT HEADER DATA: a safetensors file whose JSON header is
# HEADER and whose tensor bytes are the file DATA.
safetensors() {
  length=$(printf '%s' "$2" | wc -c | tr -d ' ')
  { le64 "$length"; printf '%s' "$2"; cat "$3"; } >"$1"
}
# header FILE: the JSON header the safetensors FILE opens with, after the
# eight little-endian length bytes this little-endian host reads as one.
header() {
  length=$(od -An -t u8 -N 8 "$1" | tr -d ' ')
  dd if="$1" bs=1 skip=8 count="$length" 2>/dev/null
}
# floats OUT COUNT BYTES: COUNT f32 values, each the four bytes BYTES
# (printf escapes, little-endian), written to OUT.
floats() {
  : >"$1"
  i=0
  while [ "$i" -lt "$2" ]; do
    # shellcheck disable=SC2059
    printf "$3" >>"$1"
    i=$((i + 1))
  done
}
ZERO='\000\000\000\000'
NAN='\000\000\300\177'
HUGE='\377\377\177\177'

# sft_adapter NAME [FLAG VALUE]...: a real adapter <program> tune sft trains on
# the fixture, at $ROOT/NAME/adapter.safetensors with its sidecar beside it.
sft_adapter() {
  name=$1
  shift
  tune 0 sft "$SFT" --output "$ROOT/$name/adapter.safetensors" "$@"
  ADAPTER="$ROOT/$name/adapter.safetensors"
  SIDECAR="$ROOT/$name/adapter.json"
}
