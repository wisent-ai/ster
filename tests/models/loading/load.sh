#!/bin/sh
# Real test of how loading a model fails (`<program>.model.checkpoint`,
# `<program>.model.config`, `<program>.model.weights`), through the built binary.
#
# `<program> model fixture create` writes a real four-layer Llama checkpoint from
# docs/examples/model/fixture.json under this run's directory; each test
# copies it, breaks one thing (a file removed, a config key changed, a
# weight file replaced) and asks `<program> generate` to load the copy. Each
# refusal is checked for its whole declared sentence (src/failures/model) and exit
# status 1, its holes the system's, a reader's and Candle's words and the families
# this build reads; the unbroken fixture is checked to load and answer first.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/loading/load.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/load-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); its Hugging Face cache lies inside that home.
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"
ME=$(id -u)
# What a model config is, as a refusal of its file names it (FORM, src/failures/model/config.rs).
CONFIG_FORM="the config.json the checkpoint's publisher wrote, one JSON object as docs/examples/model/config.json is"
# What a refusal naming the model types this build reads opens its fix with; the list
# of families is the build's own (the hole).
FAMILIES="fix: use a Hugging Face checkpoint whose model_type is one of "

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
generate() {
  expected=$1
  model=$2
  set +e
  out=$(isolated "$BIN" generate --model "$model" --prompt "describe the sea ." --max-new-tokens 1 \
    --temperature 0 --seed 1 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' generate --model %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$model" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "loading $model exited $status, expected $expected: $err"
}
# said PART...: the last command's standard error is the whole refusal: the one PART, or
# the PARTs with the system's or a library's words between them (holed,
# tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the system's or a library's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# copy NAME: a fresh copy of the fixture at $ROOT/NAME, its path in $COPY.
copy() {
  COPY="$ROOT/$1"
  cp -R "$ROOT/base" "$COPY"
}
# config NAME JQ: a copy whose config.json is the fixture's through JQ.
config() {
  copy "$1"
  jq "$2" "$ROOT/base/config.json" >"$COPY/config.json"
}

cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json "$ROOT/"
# Setup: the fixture every copy below starts from.
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$ROOT/base" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
# Setup: the unbroken fixture loads and answers.
generate 0 "$ROOT/base"
passed "the unbroken fixture loads and answers"

a_local_path_that_is_no_directory_is_refused() {
  generate 1 "$ROOT/no-such-checkpoint"
  said "Error: finding model $ROOT/no-such-checkpoint: it names a local path (it starts with /, ./, ../ or ~/) and no checkpoint directory is there: nothing is there" \
    "; observed: model: $ROOT/no-such-checkpoint; fix: name an existing checkpoint directory, or a Hugging Face model id such as org/name; \`$OWN_PROGRAM model fixture create\` writes a local one"
  passed a_local_path_that_is_no_directory_is_refused
}

a_local_path_to_a_file_is_refused() {
  generate 1 "$ROOT/fixture.json"
  said "Error: finding model $ROOT/fixture.json: it names a local path (it starts with /, ./, ../ or ~/) and no checkpoint directory is there: it is not a directory" \
    "; observed: model: $ROOT/fixture.json; fix: name an existing checkpoint directory, or a Hugging Face model id such as org/name; \`$OWN_PROGRAM model fixture create\` writes a local one"
  passed a_local_path_to_a_file_is_refused
}

an_unreadable_directory_is_refused() {
  copy closed
  chmod 000 "$COPY"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  generate 1 "$COPY"
  chmod 755 "$COPY"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: reading the checkpoint directory $COPY: this account may not read it: the file's permission bits or owner keep this account out; observed: path: $COPY (a directory, " \
    " bytes, mode 000, owner uid $ME); the system answered: " \
    "; fix: give this account read access to $COPY (\`chmod u+r $COPY\` as its owner), or name a copy it may read"
  passed an_unreadable_directory_is_refused
}

a_directory_without_a_config_is_refused() {
  copy no-config
  rm "$COPY/config.json"
  generate 1 "$COPY"
  said "Error: finding the config of checkpoint $COPY: no config.json is there; observed: path: $COPY/config.json; fix: use a checkpoint that holds its config.json (or Mistral's params.json) beside its weights, as \`$OWN_PROGRAM model fixture create\` writes one"
  passed a_directory_without_a_config_is_refused
}

a_directory_without_a_tokenizer_is_refused() {
  copy no-tokenizer
  rm "$COPY/tokenizer.json"
  generate 1 "$COPY"
  files="tokenizer.json, tokenizer.jsonl, tokenizer.model, tiktoken.model"
  said "Error: finding the tokenizer of checkpoint $COPY: $COPY publishes no tokenizer: none of $files is there; observed: looked for: $files; fix: use a checkpoint that ships its tokenizer.json, or write one beside the weights with \`$OWN_PROGRAM model tokenizer create\`"
  passed a_directory_without_a_tokenizer_is_refused
}

a_directory_without_weights_is_refused() {
  copy no-weights
  rm "$COPY/model.safetensors"
  generate 1 "$COPY"
  said "Error: finding the weights of checkpoint $COPY: $COPY holds no *.safetensors weights; observed: layout: Transformers (config.json); fix: use a checkpoint that holds its weights: *.safetensors files (Mistral's consolidated*.safetensors beside params.json), or one .gguf file beside a Transformers config and tokenizer"
  passed a_directory_without_weights_is_refused
}

an_unreadable_config_is_refused() {
  copy closed-config
  chmod 000 "$COPY/config.json"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  generate 1 "$COPY"
  chmod 644 "$COPY/config.json"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: reading the model config $COPY/config.json: this account may not read it: the file's permission bits or owner keep this account out; observed: path: $COPY/config.json (a file, $(wc -c <"$COPY/config.json" | tr -d ' ') bytes, mode 000, owner uid $ME); the system answered: " \
    "; fix: give this account read access to $COPY/config.json (\`chmod u+r $COPY/config.json\` as its owner), or name a copy it may read"
  passed an_unreadable_config_is_refused
}

a_config_that_is_not_json_is_refused() {
  copy not-json
  echo '{' >"$COPY/config.json"
  generate 1 "$COPY"
  said "Error: reading the model config $COPY/config.json: it ends before its JSON value closes: it was cut short while it was written (a full disk, a process stopped midway); observed: path: $COPY/config.json (a file, 2 bytes, mode " \
    ", owner uid $ME); the JSON reader ran out at line " ", column " ": EOF while parsing" \
    "; fix: write the model config again; it is $CONFIG_FORM"
  passed a_config_that_is_not_json_is_refused
}

a_config_that_is_not_an_object_is_refused() {
  copy not-object
  echo '[1]' >"$COPY/config.json"
  generate 1 "$COPY"
  said "Error: reading model config $COPY/config.json: it is JSON, and not one object of settings: a config states each setting under its key; observed: path: $COPY/config.json; it holds [1]; fix: use the checkpoint's config as its publisher wrote it, one JSON object, as docs/examples/model/config.json is"
  passed a_config_that_is_not_an_object_is_refused
}

a_config_naming_no_model_type_is_refused() {
  config no-type 'del(.model_type)'
  generate 1 "$COPY"
  said "Error: reading the model type of $COPY/config.json: it states no model_type, and its architectures (absent) name no model class $OWN_NAME reads in its place; observed: model_type: absent; architectures: absent; $FAMILIES" ""
  passed a_config_naming_no_model_type_is_refused
}

a_model_type_that_is_not_text_is_refused() {
  config type-number '.model_type = 3'
  generate 1 "$COPY"
  said "Error: reading the model type of $COPY/config.json: it states model_type as 3, which is not a string; observed: model_type: 3; $FAMILIES" ""
  passed a_model_type_that_is_not_text_is_refused
}

# A model type no family of this build reads is refused before any weight is read.
an_unknown_model_type_is_refused() {
  config unknown-type '.model_type = "nope"'
  generate 1 "$COPY"
  said "Error: choosing the decoder for $COPY/config.json: model architecture \"nope\" is unsupported by this $OWN_NAME build; observed: model_type: \"nope\"; $FAMILIES" ""
  passed an_unknown_model_type_is_refused
}

a_quantized_checkpoint_is_refused() {
  config quantized '.quantization_config = {"bits": 4}'
  generate 1 "$COPY"
  said "Error: choosing the decoder for $COPY/config.json: $COPY/config.json is a checkpoint quantized by an unnamed method; $OWN_NAME dequantizes gptq (4 and 8 bits), awq (4 bits, its gemm layout) and mxfp4 as it maps the weights, and no other quantization; observed: quantization_config: {\"bits\":4}; fix: use the checkpoint it was quantized from, or a gptq, awq or mxfp4 quantization of it"
  passed a_quantized_checkpoint_is_refused
}

a_config_without_a_required_key_is_refused() {
  config no-width 'del(.hidden_size)'
  generate 1 "$COPY"
  said "Error: reading the llama decoder's hidden_size from $COPY/config.json: $COPY/config.json states no hidden_size (nor n_embd, n_embed, d_model); $OWN_NAME needs the llama decoder's hidden_size (a whole number); observed: hidden_size: absent; fix: add hidden_size to the config as a whole number"
  passed a_config_without_a_required_key_is_refused
}

# A key Candle needs and a key the family reads with a default are both
# refused when stated with the wrong type; only an absent key takes the
# default.
a_key_of_the_wrong_kind_is_refused() {
  config width-text '.hidden_size = "x"'
  generate 1 "$COPY"
  said "Error: reading hidden_size from $COPY/config.json: $COPY/config.json states hidden_size as \"x\", which is not a whole number; observed: hidden_size: \"x\"; fix: state hidden_size as a whole number, the type the publisher's config class reads it as"
  passed a_key_of_the_wrong_kind_is_refused
}

a_key_read_with_a_default_of_the_wrong_kind_is_refused() {
  config bias-text '.attention_bias = "yes"'
  generate 1 "$COPY"
  said "Error: reading attention_bias from $COPY/config.json: $COPY/config.json states attention_bias as \"yes\", which is not true or false; observed: attention_bias: \"yes\"; fix: state attention_bias as true or false, the type the publisher's config class reads it as"
  passed a_key_read_with_a_default_of_the_wrong_kind_is_refused
}

a_nested_key_of_the_wrong_kind_is_refused() {
  config rope-type-number '.rope_scaling = {"rope_type": 3, "factor": 2.0}'
  generate 1 "$COPY"
  said "Error: reading rope_scaling.rope_type from $COPY/config.json: $COPY/config.json states rope_scaling.rope_type as 3, which is not a string; observed: rope_scaling.rope_type: 3; fix: state rope_scaling.rope_type as a string, the type the publisher's config class reads it as"
  passed a_nested_key_of_the_wrong_kind_is_refused
}

# What Candle's reader expected in place of the text is its words (the hole).
a_config_candle_cannot_read_is_refused() {
  config theta-text '.rope_theta = "x"'
  generate 1 "$COPY"
  said "Error: reading the llama decoder's settings from $COPY/config.json: Candle's Llama config reader needs a key this config leaves out or states with another type than it reads, after every key $OWN_NAME checks itself passed; observed: path: $COPY/config.json; the reader answered: invalid type: string \"x\"" \
    "; fix: state the key the reader names with the type it names, as the publisher's config does"
  passed a_config_candle_cannot_read_is_refused
}

a_setting_ster_does_not_implement_is_refused() {
  config activation '.hidden_act = "tanh"'
  generate 1 "$COPY"
  said "Error: reading the decoder's settings from the checkpoint's config: the config states a variant of a setting (an activation, a norm, a router score, a rotation, a layer kind) that $OWN_NAME's decoder for its family does not implement, so the decoder would compute another model than the weights were trained as; observed: $COPY/config.json declares hidden_act \"tanh\" for its llama feed-forward; $OWN_NAME implements silu" \
    "; the config states hidden_act: \"tanh\", hidden_activation: absent, activation_function: absent, mlp_hidden_act: absent; fix: load a checkpoint of a variant $OWN_NAME implements for the family (docs/guide/models/families/decoders.md lists the families $OWN_NAME runs); \`$OWN_PROGRAM support report --description \"…\"\` asks $OWN_NAME's maintainers for this one"
  passed a_setting_ster_does_not_implement_is_refused
}

two_gguf_files_are_refused() {
  copy two-gguf
  rm "$COPY/model.safetensors"
  : >"$COPY/a.gguf"
  : >"$COPY/b.gguf"
  generate 1 "$COPY"
  said "Error: mapping the GGUF weights of the checkpoint: a GGUF checkpoint is one .gguf file; this one lists 2; observed: files: " \
    "; fix: keep the one .gguf file the checkpoint is beside its config and tokenizer, and move the others out"
  passed two_gguf_files_are_refused
}

a_file_that_is_not_gguf_is_refused() {
  copy not-gguf
  rm "$COPY/model.safetensors"
  printf 'not a gguf file\n' >"$COPY/a.gguf"
  generate 1 "$COPY"
  said "Error: reading GGUF weights $COPY/a.gguf: $COPY/a.gguf is not a GGUF file: its header does not open with the GGUF magic, or names a version or value type Candle does not read; observed: path: $COPY/a.gguf (a file, 16 bytes, mode " \
    ", owner uid $ME); the reader answered: " \
    "; fix: replace it with the complete .gguf file its publisher wrote, or move it out of the checkpoint directory"
  passed a_file_that_is_not_gguf_is_refused
}

# The GGUF magic and version 3, and nothing after them.
a_gguf_file_cut_short_is_refused() {
  copy cut-gguf
  rm "$COPY/model.safetensors"
  printf 'GGUF\003\000\000\000' >"$COPY/a.gguf"
  generate 1 "$COPY"
  said "Error: reading GGUF weights $COPY/a.gguf: $COPY/a.gguf ends before its header does: it was cut short, as a download that stopped leaves it; observed: path: $COPY/a.gguf (a file, 8 bytes, mode " \
    ", owner uid $ME); the reader answered: " \
    "; fix: fetch the complete .gguf file again from where it was published"
  passed a_gguf_file_cut_short_is_refused
}

a_weight_file_that_is_not_safetensors_is_refused() {
  copy not-safetensors
  echo junk >"$COPY/model.safetensors"
  generate 1 "$COPY"
  said "Error: reading a weight file $COPY/model.safetensors: $COPY/model.safetensors is not a safetensors file: its header or its table of tensors does not parse, so it was cut short while written or is a file of another format; observed: path: $COPY/model.safetensors (a file, 5 bytes, mode " \
    ", owner uid $ME); the safetensors reader answered: " \
    "; fix: name a weight file as $OWN_NAME wrote it; a file cut short is written again by the command that made it"
  passed a_weight_file_that_is_not_safetensors_is_refused
}

weights_that_do_not_fit_the_config_are_refused() {
  config narrow '.hidden_size = 16'
  generate 1 "$COPY"
  said "Error: building the decoder of $COPY from its weights: a tensor the checkpoint stores has another shape than the decoder its config describes needs; observed: Candle: shape mismatch for model.embed_tokens.weight; the config sizes it [67, 16], the checkpoint stores [67, 64]; fix: use the config the weights were written with: a tensor's shape follows from hidden_size, intermediate_size, the head counts and vocab_size"
  passed weights_that_do_not_fit_the_config_are_refused
}

# Which tensor of layer 4 Candle asks for first is Candle's order (the hole).
weights_without_a_tensor_the_config_needs_are_refused() {
  config deeper '.num_hidden_layers = 5'
  generate 1 "$COPY"
  said "Error: building the decoder of $COPY from its weights: the decoder its config describes needs a tensor the checkpoint does not store: the config names another architecture or layer count than the weights were written for, or a shard is missing; observed: tensor model.layers.4." \
    ": the checkpoint holds no tensor of that name; fix: use the config the weights were written with, and every shard model.safetensors.index.json lists"
  passed weights_without_a_tensor_the_config_needs_are_refused
}

a_local_path_that_is_no_directory_is_refused
a_local_path_to_a_file_is_refused
an_unreadable_directory_is_refused
a_directory_without_a_config_is_refused
a_directory_without_a_tokenizer_is_refused
a_directory_without_weights_is_refused
an_unreadable_config_is_refused
a_config_that_is_not_json_is_refused
a_config_that_is_not_an_object_is_refused
a_config_naming_no_model_type_is_refused
a_model_type_that_is_not_text_is_refused
an_unknown_model_type_is_refused
a_quantized_checkpoint_is_refused
a_config_without_a_required_key_is_refused
a_key_of_the_wrong_kind_is_refused
a_key_read_with_a_default_of_the_wrong_kind_is_refused
a_nested_key_of_the_wrong_kind_is_refused
a_config_candle_cannot_read_is_refused
a_setting_ster_does_not_implement_is_refused
two_gguf_files_are_refused
a_file_that_is_not_gguf_is_refused
a_gguf_file_cut_short_is_refused
a_weight_file_that_is_not_safetensors_is_refused
weights_that_do_not_fit_the_config_are_refused
weights_without_a_tensor_the_config_needs_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
