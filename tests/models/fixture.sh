#!/bin/sh
# Real test of how `<program> model fixture create` fails (`<program>.model.fixture`,
# docs/guide/models/fixtures.md): copies of the example declaration, config
# and tokenizer declaration, each changed in one place with jq, under the
# run's own HOME. Each refusal is its whole declared sentence (src/failures/fixture),
# its holes the system's, the JSON reader's, the tokenizers library's and the sampler's
# words; nothing is written to an output a refusal names, and an output that existed
# is left as it was.
#
# Usage: tests/models/fixture.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/fixture-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh).
. tests/support/isolated.sh
ME=$(id -u)
# What a refusal of a declaration, config or tokenizer that does not read says to do
# (EXAMPLE, src/failures/fixture/declaration.rs).
EXAMPLE="docs/examples/model/fixture.json, config.json and vocabulary.json show each field; run \`$OWN_PROGRAM model fixture create --from <declaration> --output <new directory>\` again"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# create EXPECTED DECLARATION OUTPUT: run the command; $err is its stderr.
create() {
  set +e
  isolated "$BIN" model fixture create --from "$2" --output "$3" >"$ROOT/stdout" 2>"$ROOT/stderr" </dev/null
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' model fixture create --from %s --output %s\nexit: %s\nstderr: %s\n\n' "$2" "$3" "$status" "$err" >>"$REPORT"
  [ "$status" -eq "$1" ] || fail "exited $status, expected $1: $err"
}
# said PART...: the last command's standard error is the whole refusal: the one PART, or
# the PARTs with the system's or a library's words between them (holed,
# tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the system's or a library's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# inputs NAME [DECLARATION-JQ [CONFIG-JQ]]: a copy of the example inputs at
# $ROOT/NAME, changed by the jq programs; $FROM is its declaration.
inputs() {
  DIR="$ROOT/$1"
  mkdir -p "$DIR"
  cp docs/examples/model/vocabulary.json "$DIR/"
  jq "${2:-.}" docs/examples/model/fixture.json >"$DIR/fixture.json"
  jq "${3:-.}" docs/examples/model/config.json >"$DIR/config.json"
  FROM="$DIR/fixture.json"
}

inputs base
# Setup: the example declaration writes a checkpoint the program loads; later tests read
# its tokenizer and name it as an output that exists.
create 0 "$FROM" "$ROOT/base/out"
passed "the example declaration writes a checkpoint ${OWN_NAME} loads"

an_input_that_does_not_exist_is_refused() {
  create 2 "$ROOT/nowhere.json" "$ROOT/missing-out"
  said "Error: reading fixture declaration $ROOT/nowhere.json: no file is at $ROOT/nowhere.json; observed: path: $ROOT/nowhere.json (absent); fix: give the path of an existing fixture declaration; the config and tokenizer paths resolve relative to the declaration"
  [ ! -e "$ROOT/missing-out" ] || fail "a refused fixture left $ROOT/missing-out"
  passed an_input_that_does_not_exist_is_refused
}

a_config_that_does_not_exist_is_refused() {
  inputs no-config '.config = "absent.json"'
  create 2 "$FROM" "$DIR/out"
  said "Error: reading fixture config $DIR/absent.json: no file is at $DIR/absent.json; observed: path: $DIR/absent.json (absent); fix: give the path of an existing fixture config; the config and tokenizer paths resolve relative to the declaration"
  [ ! -e "$DIR/out" ] || fail "a refused fixture left $DIR/out"
  passed a_config_that_does_not_exist_is_refused
}

an_unreadable_input_is_refused() {
  inputs closed
  chmod 000 "$DIR/config.json"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  create 1 "$FROM" "$DIR/out"
  chmod 644 "$DIR/config.json"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: reading fixture config $DIR/config.json: the file cannot be read: this account may not read it, or it is no regular file; observed: path: $DIR/config.json (a file, $(wc -c <"$DIR/config.json" | tr -d ' ') bytes, mode 000, owner uid $ME); error kind PermissionDenied; the system answered: " \
    "; fix: give this account read access to $DIR/config.json (chmod u+r), or name a regular file"
  passed an_unreadable_input_is_refused
}

an_input_that_is_not_json_is_refused() {
  inputs not-json
  echo 'nope' >"$FROM"
  create 1 "$FROM" "$DIR/out"
  said "Error: reading fixture declaration $FROM: it is not JSON; observed: the JSON reader stopped at line 1, column 2: " \
    "; fix: $EXAMPLE"
  passed an_input_that_is_not_json_is_refused
}

an_input_of_another_shape_is_refused() {
  inputs shape '.' 'del(.hidden_size)'
  create 1 "$FROM" "$DIR/out"
  said "Error: reading fixture config $DIR/config.json: it is JSON, and a field the fixture config requires is missing, one it does not take is present, or one holds another type; observed: at line " \
    ", column " ": missing field \`hidden_size\`" "; fix: $EXAMPLE"
  passed an_input_of_another_shape_is_refused
}

a_config_of_another_family_is_refused() {
  inputs family '.' '.model_type = "mistral"'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture config $DIR/config.json: the fixture tensor layout requires model_type=llama, and the config declares \"mistral\"; observed: model_type: \"mistral\"; fix: set model_type to \"llama\" in $DIR/config.json; the fixture writes Llama checkpoints only"
  passed a_config_of_another_family_is_refused
}

a_feed_forward_bias_is_refused() {
  inputs mlp-bias '.' '.mlp_bias = true'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture config $DIR/config.json: the config declares mlp_bias=true, but $OWN_NAME's Llama consumer does not apply feed-forward biases; no checkpoint was written; observed: $DIR/config.json: \"mlp_bias\": true; fix: set mlp_bias to false in $DIR/config.json"
  passed a_feed_forward_bias_is_refused
}

heads_that_do_not_group_are_refused() {
  inputs heads '.' '.num_key_value_heads = 3'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture config $DIR/config.json: the 4 attention heads do not split into whole groups over the 3 key/value heads, which grouped-query attention requires; observed: num_attention_heads: 4; num_key_value_heads: 3; remainder 1; fix: set num_key_value_heads in $DIR/config.json to a divisor of 4"
  passed heads_that_do_not_group_are_refused
}

a_setting_that_is_not_finite_is_refused() {
  inputs infinite '.initialization.normalization = 1e39'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture declaration $FROM: initialization.normalization must be a finite number, and it is inf; observed: initialization.normalization: inf; fix: give initialization.normalization in $FROM a finite number"
  passed a_setting_that_is_not_finite_is_refused
}

a_negative_scale_is_refused() {
  inputs negative '.initialization.projection.scale = -1'
  create 1 "$FROM" "$DIR/out"
  said "Error: drawing fixture initialization.projection from its normal distribution: its scale, a standard deviation, is negative; observed: initialization.projection: mean $(jq '.initialization.projection.mean' "$FROM"), scale -1; the sampler answered: " \
    "; fix: give initialization.projection.scale in $FROM zero or a positive number"
  passed a_negative_scale_is_refused
}

# The element and the value the sampler drew are the sampler's (the holes).
a_scale_past_f32_is_refused() {
  inputs huge '.initialization.embedding.scale = 3e38'
  create 1 "$FROM" "$DIR/out"
  said "Error: building fixture tensor model.embed_tokens.weight of shape [67, 64]: the normal distribution it is drawn from gave a value past what f32 holds: its scale is too large; observed: model.embed_tokens.weight: element " \
    " drew " "; fix: lower the scale of the initialization model.embed_tokens.weight is drawn from in the declaration"
  passed a_scale_past_f32_is_refused
}

an_attention_bias_without_its_initialization_is_refused() {
  inputs bias '.' '.attention_bias = true'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture declaration $FROM: initialization.bias is required because the config declares attention_bias=true, and the declaration gives none; observed: $DIR/config.json: \"attention_bias\": true; $FROM: initialization.bias absent; fix: give initialization.bias in $FROM a mean and scale, or set attention_bias to false in the config"
  passed an_attention_bias_without_its_initialization_is_refused
}

a_blank_verification_prompt_is_refused() {
  inputs prompt '.verification.prompt = "  "'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture declaration $FROM: verification.prompt is required: the checkpoint is verified by forwarding it, and it is blank; observed: verification.prompt: \"  \"; fix: give verification.prompt in $FROM a text the tokenizer spells"
  passed a_blank_verification_prompt_is_refused
}

no_verification_layer_is_refused() {
  inputs no-layers '.verification.layers = []'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture declaration $FROM: verification.layers is required: the checkpoint is verified at those layers, and it lists none; observed: verification.layers: []; the config declares 4 layers; fix: list in verification.layers of $FROM at least one layer from 0 to 3"
  passed no_verification_layer_is_refused
}

a_verification_layer_past_the_model_is_refused() {
  inputs layers '.verification.layers = [0, 9]'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture declaration $FROM: verification layer 9 lies outside 4 declared layers; observed: verification.layers: [0, 9]; num_hidden_layers: 4; fix: list in verification.layers of $FROM only layers from 0 to 3"
  passed a_verification_layer_past_the_model_is_refused
}

verification_layers_listed_out_of_order_are_all_read() {
  inputs unordered '.verification.layers = [3, 1]'
  create 0 "$FROM" "$DIR/out"
  [ "$(jq -c .verification "$ROOT/stdout")" = '[{"layer":1,"width":64},{"layer":3,"width":64}]' ] \
    || fail "verification of layers [3, 1] reported $(jq -c .verification "$ROOT/stdout")"
  [ -f "$DIR/out/model.safetensors" ] || fail "the verified fixture left no $DIR/out/model.safetensors"
  passed verification_layers_listed_out_of_order_are_all_read
}

a_tokenizer_the_library_does_not_read_is_refused() {
  inputs bad-tokenizer '.tokenizer = "tokenizer.json"'
  echo '{}' >"$DIR/tokenizer.json"
  create 1 "$FROM" "$DIR/out"
  said "Error: reading fixture tokenizer $DIR/tokenizer.json: the tokenizers library does not read it as a tokenizer.json: it is not JSON, or its model, normalizer or pre-tokenizer is missing or unknown to the library; observed: path: $DIR/tokenizer.json; the library answered: " \
    "; fix: name a tokenizer.json a tokenizer saved, or declare one with a tokenizer declaration (docs/guide/models/tokenizers.md)"
  passed a_tokenizer_the_library_does_not_read_is_refused
}

# Which token past the vocabulary is named first is the library's map order (the holes).
a_token_past_the_vocabulary_is_refused() {
  inputs narrow '.tokenizer = "tokenizer.json"' '.vocab_size = 8'
  cp "$ROOT/base/out/tokenizer.json" "$DIR/tokenizer.json"
  highest=$(jq '[.model.vocab[], .added_tokens[].id] | max' "$DIR/tokenizer.json")
  create 1 "$FROM" "$DIR/out"
  said "Error: checking fixture tokenizer $DIR/tokenizer.json against the config: token " " has id " \
    ", outside config vocab_size 8, so the embedding would hold no row for it; observed: token " ": id " \
    "; vocab_size: 8; highest id: $highest; fix: set vocab_size in the config to at least $((highest + 1)), or give a tokenizer whose ids stay below 8"
  passed a_token_past_the_vocabulary_is_refused
}

a_declared_tokenizer_past_the_vocabulary_is_refused() {
  inputs narrow-declared '.' '.vocab_size = 8'
  create 1 "$FROM" "$DIR/out"
  said "Error: checking compiled fixture tokenizer $DIR/vocabulary.json against the config: the compiled tokenizer has " \
    " token identities, exceeding config vocab_size 8; observed: token identities: " "; vocab_size: 8; fix: set vocab_size in the config to at least " \
    ", or declare fewer tokens"
  passed a_declared_tokenizer_past_the_vocabulary_is_refused
}

# The example's own tokenizer.json with its vocabulary and added tokens
# emptied, which the tokenizers library reads as a tokenizer of no token.
an_empty_tokenizer_is_refused() {
  inputs empty-tokenizer '.tokenizer = "tokenizer.json"'
  jq '.model.vocab = {} | .added_tokens = []' "$ROOT/base/out/tokenizer.json" >"$DIR/tokenizer.json"
  create 1 "$FROM" "$DIR/out"
  said "Error: reading fixture tokenizer $DIR/tokenizer.json: it holds no token, so no text could be spelled for the checkpoint; observed: path: $DIR/tokenizer.json; tokens: 0; fix: name a tokenizer that holds the tokens of the verification prompt"
  [ ! -e "$DIR/out" ] || fail "a refused fixture left $DIR/out"
  passed an_empty_tokenizer_is_refused
}

a_width_past_the_host_is_refused() {
  inputs wide '.' '.head_dim = 4611686018427387904'
  create 1 "$FROM" "$DIR/out"
  said "Error: sizing the query projections of fixture config $DIR/config.json: head_dim 4611686018427387904 times 4 query heads overflows this host's 64-bit sizes; observed: head_dim: 4611686018427387904; query heads: 4; fix: lower head_dim or the head count in $DIR/config.json; a fixture is meant to be small"
  passed a_width_past_the_host_is_refused
}

# The path is shown with U+FFFD in place of the byte that is not UTF-8.
an_output_named_in_bytes_that_are_not_text_is_refused() {
  create 2 "$ROOT/base/fixture.json" "$(printf "$ROOT/out-\377")"
  shown="$ROOT/out-$(printf '\357\277\275')"
  said "Error: choosing fixture output $shown: fixture output $shown cannot be passed to $OWN_NAME's UTF-8 checkpoint loader: its name holds bytes that are not UTF-8; observed: path: $shown; fix: give --output a directory whose path is UTF-8 text"
  passed an_output_named_in_bytes_that_are_not_text_is_refused
}

an_output_that_exists_is_refused() {
  create 2 "$ROOT/base/fixture.json" "$ROOT/base/out"
  said "Error: choosing fixture output $ROOT/base/out: fixture output $ROOT/base/out already exists; choose a new directory; existing files were not changed; observed: path: $ROOT/base/out (a directory, " \
    " bytes, mode " ", owner uid $ME); fix: give --output a directory that does not exist yet"
  [ -f "$ROOT/base/out/model.safetensors" ] || fail "the existing output was changed"
  passed an_output_that_exists_is_refused
}

an_output_in_a_closed_directory_is_refused() {
  mkdir -p "$ROOT/closed"
  chmod 000 "$ROOT/closed"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  create 1 "$ROOT/base/fixture.json" "$ROOT/closed/out"
  chmod 755 "$ROOT/closed"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: choosing fixture output $ROOT/closed/out: $OWN_NAME cannot tell whether $ROOT/closed/out exists: this account may not look inside $ROOT/closed; observed: $ROOT/closed: a directory, " \
    " bytes, mode 000, owner uid $ME; error kind PermissionDenied; the system answered: " \
    "; fix: give this account search access to $ROOT/closed (chmod u+x), or choose an output elsewhere"
  passed an_output_in_a_closed_directory_is_refused
}

an_output_in_a_read_only_directory_is_refused() {
  mkdir -p "$ROOT/read-only"
  chmod 555 "$ROOT/read-only"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  create 1 "$ROOT/base/fixture.json" "$ROOT/read-only/out"
  chmod 755 "$ROOT/read-only"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: creating fixture output directory $ROOT/read-only/out: this account may not create $ROOT/read-only/out: the directory above it does not let it write; observed: $ROOT/read-only: a directory, " \
    " bytes, mode 555, owner uid $ME; the system answered: " \
    "; nothing was written; fix: give this account write access to $ROOT/read-only (chmod u+w), or choose an output elsewhere"
  passed an_output_in_a_read_only_directory_is_refused
}

an_output_below_a_file_is_refused() {
  : >"$ROOT/a-file"
  create 1 "$ROOT/base/fixture.json" "$ROOT/a-file/out"
  said "Error: creating fixture output parent $ROOT/a-file: $ROOT/a-file cannot be created although this account may write beside it: a file stands where a directory of the path should be, or the disk is full or read-only; observed: $ROOT: a directory, " \
    " bytes, mode " ", owner uid $ME; error kind " "; the system answered: " \
    "; nothing was written; fix: see what stands on the way with \`ls -ln $ROOT\`, then choose an output whose parents are directories on a writable disk"
  passed an_output_below_a_file_is_refused
}

# Which layer overflows first, at which element and to what, is the arithmetic's (the
# holes).
activations_that_overflow_are_refused() {
  inputs overflow '.initialization.projection.scale = 1e30'
  create 1 "$FROM" "$DIR/out"
  said "Error: verifying fixture $DIR/out at layer " " returned non-finite activation " " at element " \
    ": the declared initialization scales grow the activations past what f32 holds; observed: layer " ", element " ": " \
    "; " " of " " values not finite; the output was removed; fix: lower the initialization scales in the declaration (initialization.projection, embedding) and create the fixture again"
  [ ! -e "$DIR/out" ] || fail "the refused fixture left $DIR/out"
  passed activations_that_overflow_are_refused
}

an_input_that_does_not_exist_is_refused
a_config_that_does_not_exist_is_refused
an_unreadable_input_is_refused
an_input_that_is_not_json_is_refused
an_input_of_another_shape_is_refused
a_config_of_another_family_is_refused
a_feed_forward_bias_is_refused
heads_that_do_not_group_are_refused
a_setting_that_is_not_finite_is_refused
a_negative_scale_is_refused
a_scale_past_f32_is_refused
an_attention_bias_without_its_initialization_is_refused
a_blank_verification_prompt_is_refused
no_verification_layer_is_refused
a_verification_layer_past_the_model_is_refused
verification_layers_listed_out_of_order_are_all_read
a_tokenizer_the_library_does_not_read_is_refused
a_token_past_the_vocabulary_is_refused
a_declared_tokenizer_past_the_vocabulary_is_refused
an_empty_tokenizer_is_refused
a_width_past_the_host_is_refused
an_output_named_in_bytes_that_are_not_text_is_refused
an_output_that_exists_is_refused
an_output_in_a_closed_directory_is_refused
an_output_in_a_read_only_directory_is_refused
an_output_below_a_file_is_refused
activations_that_overflow_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
