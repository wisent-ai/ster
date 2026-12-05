# shellcheck shell=sh
# Sourced by tests/steering/sae.sh and tests/steering/requests/features.sh,
# not run: sparse autoencoders in SAELens' layout written byte by byte, so
# the tests read an autoencoder whose every value they know.
#
#   . "$(dirname "$0")/autoencoder.sh"
#   autoencoder DIR WIDTH DECODED

# Little-endian f32 bytes.
ZERO='\000\000\000\000'
ONE='\000\000\200\077'
MINUS_ONE='\000\000\200\277'
QUARTER='\000\000\200\076'
HALF='\000\000\000\077'
TWO='\000\000\000\100'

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
# repeat BYTES COUNT: COUNT copies of the f32 BYTES on standard output.
repeat() {
  i=0
  while [ "$i" -lt "$2" ]; do
    # shellcheck disable=SC2059
    printf "$1"
    i=$((i + 1))
  done
}
# autoencoder DIR WIDTH DECODED: an autoencoder of 4 features over a
# WIDTH-wide stream in SAELens' layout at DIR, its decoder rows DECODED
# wide. Feature 0 encodes the sum of a state's values and feature 1 its
# negation; features 2 and 3 have zero encoder columns and biases. Decoder
# row k holds one value throughout: 0.25, 0.5, 1 and 2.
autoencoder() {
  dir=$1 width=$2 decoded=$3
  mkdir -p "$dir"
  jq -n --argjson width "$width" '{d_in: $width, d_sae: 4, hook_name: "blocks.1.hook_resid_post",
    apply_b_dec_to_input: true, architecture: "standard"}' >"$dir/cfg.json"
  data="$dir/data"
  : >"$data"
  i=0
  while [ "$i" -lt "$width" ]; do
    # shellcheck disable=SC2059
    { printf "$ONE"; printf "$MINUS_ONE"; printf "$ZERO"; printf "$ZERO"; } >>"$data"
    i=$((i + 1))
  done
  for value in "$QUARTER" "$HALF" "$ONE" "$TWO"; do
    repeat "$value" "$decoded" >>"$data"
  done
  repeat "$ZERO" 4 >>"$data"
  repeat "$ZERO" "$width" >>"$data"
  encoder=$((width * 4 * 4))
  decoder=$((decoded * 4 * 4))
  header=$(jq -n -c --argjson width "$width" --argjson decoded "$decoded" --argjson e "$encoder" --argjson d "$decoder" '{
    W_enc: {dtype: "F32", shape: [$width, 4], data_offsets: [0, $e]},
    W_dec: {dtype: "F32", shape: [4, $decoded], data_offsets: [$e, ($e + $d)]},
    b_enc: {dtype: "F32", shape: [4], data_offsets: [($e + $d), ($e + $d + 16)]},
    b_dec: {dtype: "F32", shape: [$width], data_offsets: [($e + $d + 16), ($e + $d + 16 + $width * 4)]}}')
  length=$(printf '%s' "$header" | wc -c | tr -d ' ')
  { le64 "$length"; printf '%s' "$header"; cat "$data"; } >"$dir/sae_weights.safetensors"
  rm "$data"
}
