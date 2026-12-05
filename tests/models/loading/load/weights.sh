# Sourced by tests/models/loading/load.sh after its setup, never run alone:
# weight files the loader refuses, GGUF and safetensors alike.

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
