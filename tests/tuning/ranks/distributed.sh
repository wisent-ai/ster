#!/bin/sh
# Real test of a run shared by several processes (`<program>.tune.ranks`),
# through the built binary on the four-layer fixture: ranks are processes
# of this test meeting over loopback.
#
#   * two ranks train one adapter, rank 0 alone writes it and the
#     checkpoint, and one process alone continues the run from that whole
#     checkpoint (another mesh);
#   * a rank outside the world is refused before anything is read;
#   * a rendezvous rank 0 cannot listen at, a rank 0 that never starts and
#     a rank that never joins are each named;
#   * ranks of different worlds, two processes with one rank, a rank that
#     fails, a rank that stops answering and ranks training different
#     adapters each fail every rank, naming the rank that failed.
#
# Usage: tests/tuning/ranks/distributed.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=ranks
. "$(dirname "$0")/../harness.sh"

# A port of this run's own, above the ones systems hand out to services.
PORT=$((20000 + $$ % 20000))
next_port() { PORT=$((PORT + 1)); ADDRESS="[::1]:$PORT"; }

# start NAME COMMAND DEFAULTS [FLAG VALUE]...: the program tune COMMAND in the
# background, its output in $ROOT/NAME.out and $ROOT/NAME.err; its pid is
# $!.
start() {
  name=$1
  command=$2
  defaults=$3
  shift 3
  # shellcheck disable=SC2046
  isolated "$BIN" tune "$command" $(merged "$defaults" "$@") "$@" >"$ROOT/$name.out" 2>"$ROOT/$name.err" </dev/null &
}
# ended NAME PID EXPECTED: waits for the rank started as NAME, requires its
# status to be EXPECTED, and leaves its refusal in $err.
ended() {
  set +e  # failure: the rank's exit status is what this case checks: wait's status is kept in status just below
  wait "$2"
  status=$?
  set -e
  # grep exits 1 when every line was a wait line; any other failure stops the run.
  err=$(grep -v '^czekam\|^koniec czekania\|^blad czekania' "$ROOT/$1.err" || [ $? -eq 1 ])  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/grep.html
  printf 'rank %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$1" "$status" "$(cat "$ROOT/$1.out")" "$err" >>"$REPORT"
  [ "$status" -eq "$3" ] || fail "rank $1 exited $status, expected $3: $err"
}
# ranks SIZE RANK: the flags of rank RANK of SIZE meeting at $ADDRESS.
ranks() {
  echo "--world-size $1 --world-rank $2 --rendezvous $ADDRESS --rank-timeout ${TIMEOUT:-30}"
}

two_ranks_train_one_adapter_and_rank_zero_writes_it() {
  next_port
  # shellcheck disable=SC2046
  start shared1 sft "$SFT" $(ranks 2 1) --output "$ROOT/shared1/adapter.safetensors" --checkpoint "$ROOT/shared1/checkpoints" --checkpoint-every 1
  rank1=$!
  # shellcheck disable=SC2046
  tune 0 sft "$SFT" $(ranks 2 0) --output "$ROOT/shared/adapter.safetensors" --checkpoint "$ROOT/shared/checkpoints" --checkpoint-every 1
  case "$out" in *'"world_size"'*) ;; *) fail "rank 0 did not say the world size: $out" ;; esac
  case "$out" in *'"world_rank"'*) ;; *) fail "rank 0 did not say its rank: $out" ;; esac
  ended shared1 "$rank1" 0
  [ -e "$ROOT/shared/adapter.safetensors" ] || fail "rank 0 wrote no adapter"
  [ ! -e "$ROOT/shared1/adapter.safetensors" ] || fail "rank 1 wrote an adapter"
  [ -e "$ROOT/shared/checkpoints/latest" ] || fail "rank 0 wrote no checkpoint"
  [ ! -e "$ROOT/shared1/checkpoints" ] || fail "rank 1 wrote a checkpoint"
  # A whole checkpoint resumes on any mesh: one process alone continues the
  # run the two ranks began.
  tune 0 sft "$SFT" --output "$ROOT/alone/adapter.safetensors" --resume "$ROOT/shared/checkpoints"
  [ -e "$ROOT/alone/adapter.safetensors" ] || fail "one process did not finish the run two ranks began: $err"
  passed two_ranks_train_one_adapter_and_rank_zero_writes_it
}

a_rank_outside_the_world_is_refused() {
  next_port
  # shellcheck disable=SC2046
  tune 2 sft "$SFT" $(ranks 2 2)
  said "--world-rank 2 names no rank of a world of 2; ranks count from 0 to 1"
  unsaid "finding model"
  passed a_rank_outside_the_world_is_refused
}

a_rendezvous_rank_zero_cannot_listen_at_is_refused() {
  ADDRESS="256.0.0.1:9"
  # shellcheck disable=SC2046
  tune 1 sft "$SFT" $(ranks 2 0)
  said "rank 0 cannot listen at the --rendezvous address, so no other rank can join it; observed: --rendezvous 256.0.0.1:9"
  passed a_rendezvous_rank_zero_cannot_listen_at_is_refused
}

a_rank_zero_that_never_starts_is_named() {
  next_port
  # shellcheck disable=SC2046
  tune 69 sft "$SFT" $(TIMEOUT=1 ranks 2 1)
  said "rank 0 did not answer at the --rendezvous address within --rank-timeout 1 seconds"
  passed a_rank_zero_that_never_starts_is_named
}

a_rank_that_never_joins_is_named() {
  next_port
  # shellcheck disable=SC2046
  tune 69 sft "$SFT" $(TIMEOUT=1 ranks 2 0)
  said "rank 1 did not join within --rank-timeout 1 seconds"
  said "joined: 0; missing: 1"
  passed a_rank_that_never_joins_is_named
}

ranks_that_disagree_on_the_world_size_are_refused() {
  next_port
  # shellcheck disable=SC2046
  start world0 sft "$SFT" $(ranks 2 0)
  rank0=$!
  # shellcheck disable=SC2046
  tune 1 sft "$SFT" $(ranks 3 1)
  said "rank 0 stopped"
  ended world0 "$rank0" 1
  said "rank 1 declares a world of 3 ranks and rank 0 a world of 2"
  passed ranks_that_disagree_on_the_world_size_are_refused
}

two_processes_with_one_rank_are_refused() {
  next_port
  # shellcheck disable=SC2046
  start twice0 sft "$SFT" $(ranks 3 0)
  rank0=$!
  # shellcheck disable=SC2046
  start twice1 sft "$SFT" $(ranks 3 1)
  first=$!
  sleep 1
  # shellcheck disable=SC2046
  tune 1 sft "$SFT" $(ranks 3 1)
  said "rank 0 stopped"
  ended twice1 "$first" 1
  ended twice0 "$rank0" 1
  said "two processes declare --world-rank 1, so one rank of the world has two processes and another none"
  passed two_processes_with_one_rank_are_refused
}

a_rank_that_fails_is_named_by_the_others() {
  next_port
  printf '{"examples": []}' >"$ROOT/no-examples.json"
  # shellcheck disable=SC2046
  start fails1 sft "$SFT" $(ranks 2 1) --examples "$ROOT/no-examples.json"
  rank1=$!
  # shellcheck disable=SC2046
  tune 1 sft "$SFT" $(ranks 2 0)
  said "rank 1 stopped, so the run's ranks can no longer take a step together and every rank stops"
  said "rank 1 ended before the run did"
  ended fails1 "$rank1" 1
  passed a_rank_that_fails_is_named_by_the_others
}

a_rank_that_stops_answering_is_named() {
  next_port
  # Enough steps that the run is still training when rank 1 is stopped.
  # shellcheck disable=SC2046
  start silent1 sft "$SFT" $(TIMEOUT=2 ranks 2 1) --epochs 200
  rank1=$!
  # shellcheck disable=SC2046
  start silent0 sft "$SFT" $(TIMEOUT=2 ranks 2 0) --epochs 200
  rank0=$!
  waited=0
  until grep -q "joined the ring as rank 1" "$ROOT/silent1.err"; do
    [ "$waited" -lt 600 ] || fail "rank 1 never joined"
    sleep 0.05
    waited=$((waited + 1))
  done
  kill -STOP "$rank1"
  ended silent0 "$rank0" 69
  said "rank 1 sent nothing for --rank-timeout 2 seconds"
  kill -KILL "$rank1"
  # discarded: rank 1 was killed; its status says only that.
  wait "$rank1" || true
  passed a_rank_that_stops_answering_is_named
}

ranks_training_different_adapters_are_refused() {
  next_port
  # shellcheck disable=SC2046
  start diverge1 sft "$SFT" $(ranks 2 1) --rank 4
  rank1=$!
  # shellcheck disable=SC2046
  tune 1 sft "$SFT" $(ranks 2 0)
  said "the two ranks train different tensors"
  ended diverge1 "$rank1" 1
  passed ranks_training_different_adapters_are_refused
}

two_ranks_train_one_adapter_and_rank_zero_writes_it
a_rank_outside_the_world_is_refused
a_rendezvous_rank_zero_cannot_listen_at_is_refused
a_rank_zero_that_never_starts_is_named
a_rank_that_never_joins_is_named
ranks_that_disagree_on_the_world_size_are_refused
two_processes_with_one_rank_are_refused
a_rank_that_fails_is_named_by_the_others
a_rank_that_stops_answering_is_named
ranks_training_different_adapters_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
