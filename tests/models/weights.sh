#!/bin/sh
# Real test of how building a decoder from weights that parse fails
# (`<program>.model.weights`), through the built binary.
#
# The program's `model fixture create` writes a real four-layer Llama checkpoint from
# docs/examples/model/fixture.json under this run's directory; each test
# copies it and gives it weights whose header Candle reads and whose bytes
# the decoder cannot take: a GGUF file listing the embedding at an offset
# past its end, and a second safetensors file storing the embedding in
# F8_E8M0, a dtype Candle maps and the CPU does not convert to f32. Each
# refusal is checked for its whole declared sentence and exit status 1, and the
# copy's files are left as they were.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/weights.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/weights-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); its Hugging Face cache lies inside that home.
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# generate EXPECTED MODEL: one greedy token of MODEL on the CPU, its exit
# status required to be EXPECTED; $err is what it said.
generate() {
  expected=$1
  model=$2
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(isolated "$BIN" generate --model "$model" --prompt "describe the sea ." --max-new-tokens 1 \
    --temperature 0 --seed 1 --device cpu 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' generate --model %s --device cpu\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$model" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "loading $model exited $status, expected $expected: $err"
}
# said PART...: the last command's standard error is the whole refusal: the one PART, or
# the PARTs with the system's words between them (holed, tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the system's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# copy NAME: a fresh copy of the fixture at $ROOT/NAME, its path in $COPY.
copy() {
  COPY="$ROOT/$1"
  cp -R "$ROOT/base" "$COPY"
}
# unchanged FILE SUM: FILE still holds the bytes whose checksum is SUM.
unchanged() {
  [ "$(cksum <"$1")" = "$2" ] || fail "the refused load changed $1"
}

cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json "$ROOT/"
# Setup: the fixture every copy below starts from.
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$ROOT/base" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
# Setup: the unbroken fixture loads and answers.
generate 0 "$ROOT/base"
passed "the unbroken fixture loads and answers"

# A GGUF v3 header of 81 bytes listing one F32 tensor, token_embd.weight
# (64 by 67, 17152 bytes), at offset 0 of the data that starts at byte 96,
# the header aligned to 32 bytes; the file ends there.
a_gguf_tensor_that_cannot_be_read_is_refused() {
  copy cut-tensor
  rm "$COPY/model.safetensors"
  {
    printf 'GGUF\003\000\000\000'
    printf '\001\000\000\000\000\000\000\000\000\000\000\000\000\000\000\000'
    printf '\021\000\000\000\000\000\000\000token_embd.weight'
    printf '\002\000\000\000\100\000\000\000\000\000\000\000\103\000\000\000\000\000\000\000'
    printf '\000\000\000\000\000\000\000\000\000\000\000\000'
  } >"$COPY/a.gguf"
  [ "$(wc -c <"$COPY/a.gguf" | tr -d ' ')" -eq 81 ] || fail "the GGUF header is not 81 bytes"
  sum=$(cksum <"$COPY/a.gguf")
  generate 1 "$COPY"
  said "Error: reading tensor token_embd.weight of GGUF weights $COPY/a.gguf: the file lists tensor token_embd.weight and its bytes cannot be read: the file ends before the tensor's offset, or stores it in a quantization Candle does not dequantize; observed: path: $COPY/a.gguf (a file, 81 bytes, mode " \
    ", owner uid $(id -u)); asked for as model.embed_tokens.weight; the reader answered: tensor needs 17152 bytes at offset 96, only 0 remaining in file; fix: fetch the complete .gguf file again; a file whose quantization Candle does not read is published in another one beside it"
  unchanged "$COPY/a.gguf" "$sum"
  passed a_gguf_tensor_that_cannot_be_read_is_refused
}

# z.safetensors sorts after model.safetensors, so its embedding is the one
# Candle reads: [67, 64] as the config sizes it, one byte per value in
# F8_E8M0, which Candle stores and converts to no other dtype.
weights_the_device_does_not_take_are_refused() {
  copy dtype
  header='{"model.embed_tokens.weight":{"dtype":"F8_E8M0","shape":[67,64],"data_offsets":[0,4288]}}'
  {
    printf "\\$(printf '%03o' "${#header}")\\000\\000\\000\\000\\000\\000\\000"
    printf '%s' "$header"
    head -c 4288 /dev/zero
  } >"$COPY/z.safetensors"
  sum=$(cksum <"$COPY/model.safetensors")
  generate 1 "$COPY"
  said "Error: building the decoder of $COPY from its weights: the shapes fit, and the device did not build the decoder from them: it has no memory left for the weights, or does not compute in their dtype; observed: Candle's UnsupportedDTypeForOp error: unsupported dtype F8E8M0 for op to_dtype; Candle answered: unsupported dtype F8E8M0 for op to_dtype" \
    "; fix: load at a smaller --precision, on \`--device cpu\`, or a smaller checkpoint"
  unchanged "$COPY/model.safetensors" "$sum"
  passed weights_the_device_does_not_take_are_refused
}

a_gguf_tensor_that_cannot_be_read_is_refused
weights_the_device_does_not_take_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
