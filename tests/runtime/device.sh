#!/bin/sh
# Real test of how choosing the device and the precision fails
# (`<program>.runtime.device`), through `<program> generate` on the four-layer
# fixture. An unknown word, a cuda ordinal that is no number and bf16 on the
# cpu are usage refusals (exit 2); a device this binary was built without
# exits 1: cuda (and cuda:N) on a macOS build, metal on any other.
#
# Usage: the product's `TEST_CUDA_BUILD` variable=1 tests/runtime/device.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>; it must be a cuda build)
AREA=device
. "$(dirname "$0")/harness.sh"

an_unknown_device_is_refused() {
  generate 2 "$MODEL" "describe the sea ." --device tpu
  said "error: invalid value 'tpu' for '--device <DEVICE>': reading the device: unknown device \"tpu\"; expected cpu, metal, cuda, or cuda:N; observed: --device \"tpu\"; fix: give --device cpu, metal, cuda (the first GPU) or cuda:N (the GPU at N, counted from 0)

For more information, try '--help'."
  passed an_unknown_device_is_refused
}

a_cuda_ordinal_that_is_no_number_is_refused() {
  generate 2 "$MODEL" "describe the sea ." --device cuda:one
  # The hole is the standard library's words for a number it could not read.
  said "error: invalid value 'cuda:one' for '--device <DEVICE>': reading the device: --device \"cuda:one\" names no CUDA device: the ordinal after cuda: is \"one\", which is no whole number counted from 0; observed: --device \"cuda:one\"; reading \"one\" as a number: " "; fix: give --device cuda:N with N the GPU's index as the driver counts them (nvidia-smi lists them), such as cuda:1, or cuda for the first

For more information, try '--help'."
  passed a_cuda_ordinal_that_is_no_number_is_refused
}

a_device_this_build_lacks_is_refused() {
  case "$(uname -s)" in Darwin) lacking=cuda ;; *) lacking=metal ;; esac
  generate 1 "$MODEL" "describe the sea ." --device "$lacking"
  said "Error: opening the $lacking device: this $OWN_NAME binary was built without the $lacking feature; observed: --device $lacking; fix: run with --device cpu, or install the $OWN_NAME build for this machine that carries $lacking"
  # An ordinal is read before the device is opened, so cuda:1 on a build
  # without cuda is refused for the feature, not for the number.
  if [ "$lacking" = cuda ]; then
    generate 1 "$MODEL" "describe the sea ." --device cuda:1
    said "Error: opening the cuda device: this $OWN_NAME binary was built without the cuda feature; observed: --device cuda; fix: run with --device cpu, or install the $OWN_NAME build for this machine that carries cuda"
  fi
  passed a_device_this_build_lacks_is_refused
}

# Only a binary built with the cuda feature (release/build.sh's
# linux-amd64-cuda-* platforms) asks a driver for a device; the default
# build and the macOS build refuse cuda before any driver is asked, and a
# metal build on Apple silicon always opens its GPU, so this case requires
# the product's `TEST_CUDA_BUILD` variable=1, saying BINARY names a cuda build, and fails naming it
# otherwise; it runs last so every other case has run. CUDA_VISIBLE_DEVICES
# set empty makes the real driver show this process no GPU, so cuda:0 does
# not open.
a_device_that_does_not_open_is_refused() {
  # fallback: an unset variable reads as empty so the refusal below names it under set -u
  [ "$(own_value TEST_CUDA_BUILD)" = 1 ] \
    || fail "${OWN_PREFIX}TEST_CUDA_BUILD is required: set it to 1 with BINARY naming a binary built with --features cuda (release/build.sh's linux-amd64-cuda-* platforms)"
  # CUDA_VISIBLE_DEVICES, which `isolated` passes on only when given it, set
  # empty for this one command.
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(isolated CUDA_VISIBLE_DEVICES= "$BIN" generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 --device cuda:0 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ CUDA_VISIBLE_DEVICES= '"${OWN_ID}"' generate --device cuda:0\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq 1 ] || fail "${OWN_ID} generate --device cuda:0 exited $status, expected 1: $err"
  # The hole is the cuda driver's own answer.
  said "Error: opening the cuda:0 device: this build carries the cuda backend, and the machine's cuda driver opened no device: no such GPU is present, or its driver refused (too old, or held by another process); observed: --device cuda:0; the driver answered: " "; fix: run with --device cpu, or check that this machine's cuda driver answers"
  [ -z "$out" ] || fail "a device that did not open answered: $out"
  passed a_device_that_does_not_open_is_refused
}

an_unknown_precision_is_refused() {
  generate 2 "$MODEL" "describe the sea ." --precision f64
  said "error: invalid value 'f64' for '--precision <PRECISION>': reading the precision: unknown precision \"f64\"; expected f32, f16, bf16, q8, or q4; observed: --precision \"f64\"; fix: give --precision f32, f16, bf16, q8 or q4

For more information, try '--help'."
  passed an_unknown_precision_is_refused
}

bf16_on_the_cpu_is_refused() {
  generate 2 "$MODEL" "describe the sea ." --precision bf16 --device cpu
  said "Error: mapping the weights of $MODEL at bf16 on the cpu: bf16 has no CPU matmul kernel in this Candle build, so the run would load the whole checkpoint and then fail at its first projection; observed: --precision bf16 --device cpu (cpu is the device when --device is left out); nothing of $MODEL was read; fix: use --precision f16 for half precision on cpu, or --device metal or --device cuda for bf16"
  passed bf16_on_the_cpu_is_refused
}

an_unknown_device_is_refused
a_cuda_ordinal_that_is_no_number_is_refused
a_device_this_build_lacks_is_refused
an_unknown_precision_is_refused
bf16_on_the_cpu_is_refused
a_device_that_does_not_open_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
