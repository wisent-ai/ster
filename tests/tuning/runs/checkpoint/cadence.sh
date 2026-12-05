# Sourced by tests/tuning/runs/checkpoint.sh after its setup, never run
# alone: a checkpoint fetched from the object store, and the cadence a run
# checkpoints by.

# The good run sent its newest checkpoint off the host as it wrote it. A
# host that does not hold the run's directory fetches that checkpoint and
# continues from it; one whose run was never sent is refused naming where
# it looked.
a_resume_this_host_does_not_hold_is_fetched() {
  [ "$(cat "$AUTHORITY_STORE/$OWN_ID/runs/good/latest")" = "$GOOD_STEP" ] \
    || fail "the store's latest of the good run is not $GOOD_STEP"
  cmp "$ROOT/good/$GOOD_STEP/tensors.safetensors" "$AUTHORITY_STORE/$OWN_ID/runs/good/$GOOD_STEP/tensors.safetensors" \
    || fail "the store holds other tensors than the good run's newest checkpoint"
  mv "$ROOT/good" "$ROOT/good-held"
  resume 0 "$ROOT/good"
  said "fetched checkpoint $GOOD_STEP of run good from ${AUTHORITY_ID}://$OWN_ID/runs/good/ into $ROOT/good"
  cmp "$ROOT/good-held/$GOOD_STEP/tensors.safetensors" "$ROOT/good/$GOOD_STEP/tensors.safetensors" \
    || fail "the fetched checkpoint's tensors are not the ones sent"
  # The authority could not answer: exit 69, as every cause whose infrastructure is down.
  resume 69 "$ROOT/never-sent"
  said "Error: fetching the newest checkpoint of --resume $ROOT/never-sent from ${AUTHORITY_ID}://$OWN_ID/runs/never-sent/: this host does not hold --resume $ROOT/never-sent, and the checkpoint its run sent off its host could not be fetched from ${AUTHORITY_NAME}'s object store"
  [ ! -e "$ROOT/never-sent" ] || fail "a fetch that failed left $ROOT/never-sent behind"
  passed a_resume_this_host_does_not_hold_is_fetched
}

# A run given neither --checkpoint nor --checkpoint-after keeps no checkpoint:
# no interval is assumed, so it writes none, in a directory of its own or
# anywhere else, and sends none off its host.
a_run_that_names_no_cadence_writes_none() {
  sent=$(find "$AUTHORITY_STORE" -type f 2>/dev/null | sort)
  tune 0 sft "$SFT" --output "$ROOT/unkept/adapter.safetensors"
  [ -f "$ROOT/unkept/adapter.safetensors" ] || fail "the run kept no adapter: $err"
  [ ! -e "$ROOT/home/.$OWN_ID/runs" ] || fail "a run that names no cadence wrote $(ls "$ROOT/home/.$OWN_ID/runs")"
  [ "$(find "$AUTHORITY_STORE" -type f 2>/dev/null | sort)" = "$sent" ] || fail "a run that names no cadence sent a checkpoint off its host"
  passed a_run_that_names_no_cadence_writes_none
}

# A run given --checkpoint-after (here 1 millisecond, which every step of the
# fixture outlasts) checkpoints into a directory of its own under
# ~/.<program>/runs/ by working time, and sends it off its host.
a_run_given_a_working_interval_checkpoints_by_it() {
  tune 0 sft "$SFT" --output "$ROOT/timed/adapter.safetensors" --checkpoint-after 1
  runs=$(ls "$ROOT/home/.$OWN_ID/runs")
  [ "$(printf '%s\n' "$runs" | wc -l | tr -d ' ')" = 1 ] || fail "a run given --checkpoint-after kept not one run directory: $runs"
  [ -f "$ROOT/home/.$OWN_ID/runs/$runs/latest" ] || fail "the run's directory names no newest checkpoint"
  newest=$(cat "$ROOT/home/.$OWN_ID/runs/$runs/latest")
  [ "$(cat "$AUTHORITY_STORE/$OWN_ID/runs/$runs/latest")" = "$newest" ] || fail "the run's newest checkpoint $newest was not sent off its host"
  passed a_run_given_a_working_interval_checkpoints_by_it
}
