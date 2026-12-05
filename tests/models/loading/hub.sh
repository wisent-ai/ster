#!/bin/sh
# Real test of how reading a model from the Hugging Face Hub fails
# (`<program>.model.checkpoint`), through the built binary and the real Hub.
#
# A repository id nobody publishes is asked for under an empty Hugging Face
# cache: the Hub answers it as invisible to this account, and the load is
# refused as an unknown repository (exit 1), not as the Hub being down. A
# published tiny checkpoint is asked for under a cache directory this
# account may not write: its file list arrives and its first file cannot be
# put into the cache. The same checkpoint is loaded into a cache of its
# own, its weights file is removed from the cached snapshot (a cache an
# interrupted copy or a cleanup left partial), and the next load fetches
# that file again and ends as the whole cache's did. A token stored under
# HF_HOME that this account may not read is refused before any request goes.
#
# The answers the real Hub cannot be made to give on demand come from the
# Hub client's own endpoint variable, HF_ENDPOINT: pointed at the discard port of the IPv6 loopback,
# where nothing listens, no answer comes; pointed at httpbin.org's
# /status/CODE, every request is answered CODE (the path the client builds
# below the endpoint lands in the query, which httpbin ignores). Each is
# refused with its whole declared sentence and exit status, the Hub client's and
# the system's words its holes, and nothing is written into the cache.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/loading/hub.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/hub-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); its Hugging Face cache lies inside that home.
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"
# A repository name this run makes up, so nobody can have published it.
MISSING="wisent-ai/${OWN_ID}-no-such-model-$RUN"
# Where httpbin.org answers every request with the status that ends it.
STATUS="https://httpbin.org/status"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2  # https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/unistd.h.html
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# fetch EXPECTED MODEL [NAME=VALUE...]: the program's `generate` on the Hub id MODEL
# under the environment assignments given, its exit status required to be
# EXPECTED (or any, when EXPECTED is "any"); $status is the status, $out and
# $err are what it printed.
fetch() {
  expected=$1
  model=$2
  shift 2
  set +e
  out=$(isolated "$@" "$BIN" generate --model "$model" --prompt "describe the sea ." --max-new-tokens 1 \
    --temperature 0 --seed 1 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ %s '"${OWN_ID}"' generate --model %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$model" "$status" "$out" "$err" >>"$REPORT"
  [ "$expected" = any ] || [ "$status" -eq "$expected" ] || fail "generate --model $model ($*) exited $status, expected $expected: $err"
}
# said PART...: the last command's standard error is the whole refusal: the PARTs with
# the Hub's, its client's or the system's words between them (holed,
# tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the Hub's, its client's or the system's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# uncached: a refused listing wrote nothing into the run's Hugging Face cache.
uncached() {
  [ ! -e "$HF_HOME/hub" ] || fail "a refused listing wrote into $HF_HOME/hub: $(ls -AR "$HF_HOME/hub")"
}

# Whether the Hub answers 401 or 404 is its own choice (the hole).
an_unknown_repository_is_refused() {
  fetch 1 "$MISSING"
  said "Error: reading model repository $MISSING on the Hugging Face Hub: the Hub answered 40" \
    ": no repository $MISSING at revision main is visible to this account; observed: GET https://huggingface.co/api/models/$MISSING/revision/main answered HTTP 40" \
    "; fix: name a repository and revision that exist on https://huggingface.co, or a local checkpoint directory; for a gated or private repository, store a Hugging Face token in \$HF_HOME/token (default ~/.cache/huggingface/token)"
  uncached
  passed an_unknown_repository_is_refused
}

an_unreachable_hub_is_refused() {
  fetch 69 "$MISSING" HF_ENDPOINT=http://[::1]:9
  said "Error: fetching the file list of $MISSING at revision main from the Hugging Face Hub: no answer came from the Hub: the connection was not made or broke (no network, a name the resolver does not know, a proxy or TLS failing); observed: GET http://[::1]:9/api/models/$MISSING/revision/main: status: none; the client answered: request error: " \
    "; fix: run the command again once https://huggingface.co answers from this machine; the files already fetched stay in the Hugging Face cache"
  uncached
  passed an_unreachable_hub_is_refused
}

a_hub_that_limits_requests_is_refused() {
  fetch 69 "$MISSING" HF_ENDPOINT="$STATUS/429?path="
  said "Error: fetching the file list of $MISSING at revision main from the Hugging Face Hub: the Hub answered 429: it limits how often this account or address may ask, and this request passed the limit; observed: GET $STATUS/429?path=/api/models/$MISSING/revision/main answered HTTP 429: request error: " \
    "; fix: run the command again after a while, or store a Hugging Face token in \$HF_HOME/token, which the Hub allows more requests"
  uncached
  passed a_hub_that_limits_requests_is_refused
}

a_hub_that_fails_on_its_side_is_refused() {
  fetch 69 "$MISSING" HF_ENDPOINT="$STATUS/503?path="
  said "Error: fetching the file list of $MISSING at revision main from the Hugging Face Hub: the Hub answered 503: it failed on its side, so the request was right and the Hub could not serve it; observed: GET $STATUS/503?path=/api/models/$MISSING/revision/main answered HTTP 503: request error: " \
    "; fix: run the command again once https://status.huggingface.co shows the Hub serving; the files already fetched stay in the Hugging Face cache"
  uncached
  passed a_hub_that_fails_on_its_side_is_refused
}

a_request_the_hub_refuses_is_refused() {
  fetch 1 "$MISSING" HF_ENDPOINT="$STATUS/400?path="
  said "Error: fetching the file list of $MISSING at revision main from the Hugging Face Hub: the Hub answered 400, which says this request itself is wrong: a revision of another form, a file the Hub serves no more, or an address the client built from a model id the Hub does not read; observed: model: $MISSING; revision: main; GET $STATUS/400?path=/api/models/$MISSING/revision/main answered HTTP 400: request error: " \
    "; fix: check the model id and --revision against https://huggingface.co/$MISSING, then run again"
  uncached
  passed a_request_the_hub_refuses_is_refused
}

# The file list of a published tiny checkpoint arrives from the real Hub;
# its first file, tokenizer.json, cannot be put into a cache directory this
# account may only read.
a_cache_the_client_cannot_write_is_refused() {
  home="$ROOT/read-only-cache"
  mkdir -p "$home/hub"
  chmod 555 "$home/hub"
  fetch 1 hf-internal-testing/tiny-random-gpt2 HF_HOME="$home"
  left=$(ls -A "$home/hub")
  chmod 755 "$home/hub"
  [ -z "$left" ] || fail "a refused download left $left in $home/hub"
  said "Error: fetching tokenizer.json of hf-internal-testing/tiny-random-gpt2 from the Hugging Face Hub: the file arrived and could not be written into the Hugging Face cache $home/hub: the cache directory is not writable for this account, or its disk is full; observed: GET https://huggingface.co/hf-internal-testing/tiny-random-gpt2/resolve/main/tokenizer.json; cache: $home/hub (a directory, " \
    " bytes, mode 555, owner uid $(id -u)); the client answered: " \
    "; fix: let this account write $home/hub and free space on its disk (\`df -h $home/hub\`), or point HF_HOME at a writable directory"
  passed a_cache_the_client_cannot_write_is_refused
}

# A snapshot missing a file its listing names is a miss, not an error: the
# next load fetches the file into the cache again and answers exactly as the
# load over the whole cache did.
a_cache_missing_a_weights_file_fetches_it_again() {
  home="$ROOT/partial-cache"
  model=hf-internal-testing/tiny-random-gpt2
  # Setup: the load over an empty cache, which fills it.
  fetch any "$model" HF_HOME="$home"
  whole_status=$status whole_out=$out whole_err=$err
  snapshot=$(ls -d "$home"/hub/models--hf-internal-testing--tiny-random-gpt2/snapshots/*/)
  weights=$(ls "$snapshot" | grep '\.safetensors$' || [ $? -eq 1 ])
  [ -n "$weights" ] || fail "the load over an empty cache left no .safetensors file in $snapshot: $(ls -A "$snapshot")"
  for name in $weights; do rm "$snapshot$name"; done
  fetch "$whole_status" "$model" HF_HOME="$home"
  [ "$out" = "$whole_out" ] || fail "over the partial cache the load printed '$out', over the whole cache '$whole_out'"
  [ "$err" = "$whole_err" ] || fail "over the partial cache the load said '$err', over the whole cache '$whole_err'"
  for name in $weights; do
    [ -s "$snapshot$name" ] || fail "the load over the partial cache did not fetch $name into $snapshot again"
  done
  passed a_cache_missing_a_weights_file_fetches_it_again
}

# A token `huggingface-cli login` stored that this account may not read is
# refused before any request: sending none would answer a gated repository
# as unknown, which says nothing of the token. HF_TOKEN is left empty, which
# counts as unset, so the stored token is the one the client reads.
an_unreadable_stored_token_is_refused() {
  home="$ROOT/unreadable-token"
  mkdir -p "$home"
  printf 'hf_unreadable' >"$home/token"
  chmod 000 "$home/token"
  fetch 1 "$MISSING" HF_HOME="$home" HF_TOKEN=
  chmod 600 "$home/token"
  said "Error: fetching the file list of $MISSING at revision main from the Hugging Face Hub: the Hugging Face token stored at $home/token cannot be read, and HF_TOKEN names none, so the request would go without the token and a gated or private repository would answer as unknown; observed: token: $home/token (a file, 13 bytes, mode 000, owner uid $(id -u)); error kind PermissionDenied; the system answered: " \
    "; fix: let this account read $home/token (\`chmod u+r $home/token\`), set HF_TOKEN to the token, or remove $home/token to read public repositories only"
  [ ! -e "$home/hub" ] || fail "a refused listing wrote into $home/hub: $(ls -AR "$home/hub")"
  passed an_unreadable_stored_token_is_refused
}

an_unknown_repository_is_refused
an_unreachable_hub_is_refused
a_hub_that_limits_requests_is_refused
a_hub_that_fails_on_its_side_is_refused
a_request_the_hub_refuses_is_refused
a_cache_the_client_cannot_write_is_refused
a_cache_missing_a_weights_file_fetches_it_again
an_unreadable_stored_token_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
