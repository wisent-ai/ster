#!/bin/sh
# Real test of the program's `tune dpo`, direct preference optimization on the
# four-layer fixture over docs/examples/pairs.json: the adapter and the
# sidecar a run writes, read back from disk; the same run under the ipo
# loss and from the workspace's active set; and the refusals of this
# command no other trainer's test makes (a setting left out, no pair set to
# read, a pair set that is not there, an output that is a directory). The
# settings every trainer shares are refused in tests/tuning/scales/
# settings.sh, tests/tuning/runs/objectives.sh and adapters.sh.
#
# Usage: tests/tuning/verbs/dpo.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=dpo
. "$(dirname "$0")/../harness.sh"

OUTPUT="$ROOT/dpo/adapter.safetensors"
SIDECAR="$ROOT/dpo/adapter.json"
# The sixteen factors rank 2 trains on the query (64 outputs) and value (32
# outputs) projections of the fixture's four 64-wide layers, all in f32.
FACTORS=$(jq -n -c '[range(4) as $layer | ({target: "query", rows: 64}, {target: "value", rows: 32}) as $p
  | {key: "layers.\($layer).\($p.target).a", dtype: "F32", shape: [2, 64]},
    {key: "layers.\($layer).\($p.target).b", dtype: "F32", shape: [$p.rows, 2]}] | sort_by(.key)')
# factors FILE: the tensors of the safetensors FILE, by name, dtype and shape.
factors() {
  header "$1" | jq -c '[to_entries[] | select(.key != "__metadata__")
    | {key, dtype: .value.dtype, shape: .value.shape}] | sort_by(.key)'
}
# trained LOSS: the adapter at $OUTPUT, its sidecar and the report on stdout
# are those of a LOSS run over the 8 pairs, one step a pair.
trained() {
  [ "$(printf '%s' "$out" | jq -r .path)" = "$OUTPUT" ] || fail "the run reported another path than $OUTPUT: $out"
  printf '%s' "$out" | jq -e --arg loss "$1" '.report | .loss == $loss and .beta == 0.1 and .pairs == 8
    and .trained_pairs == 8 and .skipped_long == 0 and .epochs == 1 and .steps == 8
    and .trainable_tensors == 16 and .trainable_parameters == 1792 and .rank == 2 and .alpha == 4
    and .targets == ["query", "value"] and .layers == [0, 1, 2, 3] and .precision == "f32"
    and .accuracy >= 0 and .accuracy <= 1 and (.first_loss | type) == "number"
    and (.final_loss | type) == "number"' >/dev/null || fail "the $1 report is not that of the run: $out"
  jq -e --arg model "$MODEL" '.schema_version == 1 and .product == "'"${OWN_ID}"'" and .kind == "adapter"
    and .model == $model and .model_revision == null and .rank == 2 and .alpha == 4
    and .targets == ["query", "value"] and .layers == [0, 1, 2, 3] and .hidden_size == 64' \
    "$SIDECAR" >/dev/null || fail "the sidecar $SIDECAR is not that of the run: $(cat "$SIDECAR")"
  [ "$(jq -cS .train "$SIDECAR")" = "$(printf '%s' "$out" | jq -cS .report)" ] \
    || fail "the sidecar's train record differs from the report the run printed"
  [ "$(factors "$OUTPUT")" = "$FACTORS" ] || fail "the adapter holds $(factors "$OUTPUT"), not $FACTORS"
}
no_adapter() {
  [ ! -e "$OUTPUT" ] && [ ! -e "$SIDECAR" ] || fail "a refused run wrote $OUTPUT or its sidecar"
}

a_preference_run_writes_its_adapter_and_sidecar() {
  tune 0 dpo "$DPO"
  trained dpo
  cp "$OUTPUT" "$ROOT/first.safetensors"
  tune 0 dpo "$DPO"
  cmp -s "$OUTPUT" "$ROOT/first.safetensors" || fail "the same run of the same seed wrote other weights"
  passed a_preference_run_writes_its_adapter_and_sidecar
}

# IPO averages over each side's answer tokens, so its pairs state the prompt
# both sides answer.
an_ipo_run_writes_its_adapter_and_sidecar() {
  rm -r "$ROOT/dpo"
  jq '.pairs |= map(. + {prompt: "describe the sea ."})' "$ROOT/pairs.json" >"$ROOT/prompted.json"
  tune 0 dpo "$DPO" --loss ipo --pairs "$ROOT/prompted.json"
  trained ipo
  cmp -s "$OUTPUT" "$ROOT/first.safetensors" && fail "the ipo loss trained the weights the dpo loss did"
  passed an_ipo_run_writes_its_adapter_and_sidecar
}

a_run_without_pairs_and_no_active_set_is_refused() {
  rm -r "$ROOT/dpo"
  # shellcheck disable=SC2086
  run 1 tune dpo $(merged "$DPO" --pairs x)
  said "Error: choosing the pair set to read: no active ${OWN_NAME} pair set; observed: the workspace holds none; fix: pass --pairs, select an imported set with \`${OWN_ID} workspace select <id>\`, or import one with \`${OWN_ID} workspace import\`"
  no_adapter
  passed a_run_without_pairs_and_no_active_set_is_refused
}

# The active set is the workspace's copy of the same pairs, so the run on it
# writes the weights the run naming the file wrote.
a_run_without_pairs_trains_on_the_active_set() {
  run 0 workspace import "$ROOT/pairs.json" --name calm
  run 0 workspace select calm
  # shellcheck disable=SC2086
  run 0 tune dpo $(merged "$DPO" --pairs x)
  trained dpo
  cmp -s "$OUTPUT" "$ROOT/first.safetensors" || fail "the active set trained other weights than its source"
  passed a_run_without_pairs_trains_on_the_active_set
}

a_missing_pair_set_is_refused() {
  rm -r "$ROOT/dpo"
  tune 1 dpo "$DPO" --pairs "$ROOT/absent.json"
  # The hole is the system's words for the missing file.
  said "Error: reading pair set $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the pair set named; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name an existing pair-set file (\`ls -ln $ROOT\` shows what that directory holds), or write one with \`$OWN_PROGRAM pairs add --pairs $ROOT/absent.json --positive <text> --negative <text>\`"
  no_adapter
  passed a_missing_pair_set_is_refused
}

a_setting_left_out_is_refused() {
  # shellcheck disable=SC2086
  run 2 tune dpo $(merged "$DPO" --beta x)
  # The hole is the argument list the parser lays out on the usage line.
  said "error: the following required arguments were not provided:
  --beta <BETA>

Usage: $OWN_PROGRAM tune dpo " "

For more information, try '--help'."
  no_adapter
  passed a_setting_left_out_is_refused
}

# The run trains, and the adapter is refused where the directory stands;
# the directory is left as it was and no sidecar is written.
an_output_that_is_a_directory_is_refused() {
  mkdir -p "$ROOT/occupied"
  tune 1 dpo "$DPO" --output "$ROOT/occupied"
  # The holes are the directory's state and the system's words, the system's.
  said "Error: writing the adapter's weights $ROOT/occupied: $ROOT/occupied is a directory, and the adapter's weights is one file; observed: path: $ROOT/occupied (a directory, " \
    "; the weights file may hold part of the adapter, and no sidecar was written; the system answered: " \
    "; fix: name a file path for the adapter's weights, not the directory $ROOT/occupied"
  [ -d "$ROOT/occupied" ] && [ -z "$(ls -A "$ROOT/occupied")" ] || fail "the refused run changed $ROOT/occupied"
  [ ! -e "$ROOT/occupied.json" ] || fail "a refused run wrote the sidecar $ROOT/occupied.json"
  passed an_output_that_is_a_directory_is_refused
}

a_preference_run_writes_its_adapter_and_sidecar
an_ipo_run_writes_its_adapter_and_sidecar
a_run_without_pairs_and_no_active_set_is_refused
a_run_without_pairs_trains_on_the_active_set
a_missing_pair_set_is_refused
a_setting_left_out_is_refused
an_output_that_is_a_directory_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
