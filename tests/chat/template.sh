#!/bin/sh
# Real test of how a checkpoint's chat template fails (`<program>.chat.template`),
# through `<program> generate` and `<program> tune sft` on copies of the four-layer
# fixture whose tokenizer_config.json is docs/examples/chat-template's
# through jq, or which carry a chat_template.jinja beside it. A template is
# read when the model loads and refused only by a run that applies it. Every
# refusal is compared whole, as src/failures/asks/chat.rs declares it; its holes
# are the template engine's and the system's words.
#
# Usage: tests/chat/template.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/chat/template-$RUN"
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
# What every refusal of a template read from the checkpoint says to do (REFETCH,
# src/failures/asks/chat.rs).
REFETCH="fetch the checkpoint's tokenizer_config.json and chat_template.jinja again, or run with --chat-template off to encode raw text"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
run() {
  expected=$1
  shift
  set +e
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: the last command's standard error, its wait lines aside, is the whole
# refusal: the one PART, or the PARTs with the engine's or the system's words between them
# (holed, tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the engine's or the system's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
generate() {
  expected=$1
  model=$2
  shift 2
  run "$expected" generate --model "$model" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 "$@"
}
# templated NAME JQ: a copy of the fixture at $ROOT/NAME whose
# tokenizer_config.json is the example's through JQ.
templated() {
  COPY="$ROOT/$1"
  cp -R "$ROOT/base" "$COPY"
  jq "$2" docs/examples/chat-template/tokenizer_config.json >"$COPY/tokenizer_config.json"
}

cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json "$ROOT/"
# Setup: the fixture every copy below starts from.
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$ROOT/base" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
templated chat '.'
# Setup: the example template is applied and the model answers.
generate 0 "$COPY"
passed "the example template is applied and the model answers"
cp docs/examples/tuning/examples.json "$ROOT/examples.json"

an_unknown_mode_is_refused() {
  generate 2 "$ROOT/chat" --chat-template sometimes
  said "error: invalid value 'sometimes' for '--chat-template <CHAT_TEMPLATE>': reading the chat template mode: unknown chat template mode \"sometimes\"; expected auto or off; observed: --chat-template \"sometimes\"; fix: give --chat-template auto or off

For more information, try '--help'."
  passed an_unknown_mode_is_refused
}

an_unreadable_template_is_refused() {
  templated closed '.'
  printf '{{ messages[0].content }}' >"$COPY/chat_template.jinja"
  chmod 000 "$COPY/chat_template.jinja"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  generate 1 "$COPY"
  said "Error: reading chat template $COPY/chat_template.jinja: the file cannot be read: this account may not read it; observed: path: $COPY/chat_template.jinja (a file, $(wc -c <"$COPY/chat_template.jinja" | tr -d ' ') bytes, mode 000, owner uid $ME); the system answered: " \
    "; fix: give this account read access to $COPY/chat_template.jinja (chmod u+r), or fetch the checkpoint's tokenizer files again"
  # Read back: with the template off, the same checkpoint answers.
  generate 0 "$COPY" --chat-template off
  chmod 644 "$COPY/chat_template.jinja"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  passed an_unreadable_template_is_refused
}

a_template_of_no_known_form_is_refused() {
  templated number '.chat_template = 3'
  generate 1 "$COPY"
  said "Error: reading the chat_template of the tokenizer config: it is neither a template nor a list of them; observed: chat_template: 3; config: $COPY/tokenizer_config.json; fix: $REFETCH"
  passed a_template_of_no_known_form_is_refused
}

a_template_list_without_a_default_is_refused() {
  templated named '.chat_template = [{"name": "tool_use", "template": "x"}, {"name": "rag", "template": "y"}]'
  generate 1 "$COPY"
  said "Error: reading the chat_template of the tokenizer config: it lists several named templates and none of them is the default, and only the default is the conversation format; observed: names listed: \"tool_use\", \"rag\"; config: $COPY/tokenizer_config.json; fix: $REFETCH"
  passed a_template_list_without_a_default_is_refused
}

a_template_entry_without_text_is_refused() {
  templated entry '.chat_template = [{"name": "default"}]'
  generate 1 "$COPY"
  said "Error: reading the chat_template of the tokenizer config: its chosen entry \"default\" holds no template string; observed: entry: {\"name\":\"default\"}; config: $COPY/tokenizer_config.json; fix: $REFETCH"
  # Read back: with the template off, the same checkpoint answers.
  generate 0 "$COPY" --chat-template off
  passed a_template_entry_without_text_is_refused
}

a_template_using_an_undeclared_token_is_refused() {
  templated no-bos 'del(.bos_token)'
  generate 1 "$COPY"
  said "Error: compiling the chat template: the template writes bos_token, but the tokenizer config declares none, so every rendering would lack it; observed: bos_token: absent from tokenizer config $COPY/tokenizer_config.json; the template read from the chat_template of $COPY/tokenizer_config.json; fix: $REFETCH"
  passed a_template_using_an_undeclared_token_is_refused
}

a_template_that_does_not_parse_is_refused() {
  templated unparsable '.chat_template = "{% for %}"'
  generate 1 "$COPY"
  said "Error: compiling the chat template: the template does not parse: it is not Jinja the template engine reads, so a tag, expression or filter in it is malformed; observed: line 1 of the template; the engine answered: " \
    "; fix: $REFETCH"
  passed a_template_that_does_not_parse_is_refused
}

a_template_that_raises_is_refused() {
  templated raising '.chat_template = "{{ raise_exception(\"only system turns\") }}"'
  generate 1 "$COPY"
  said "Error: rendering 1 turn(s) through the chat template: the template failed to render them: the template itself refuses these turns (its raise_exception), as a template does for an order of roles it does not accept; observed: roles: user; the template said: " \
    "only system turns" "; fix: give the turns the template accepts (its raise_exception says which), or run with --chat-template off"
  passed a_template_that_raises_is_refused
}

a_template_calling_an_unknown_method_is_refused() {
  templated method '.chat_template = "{{ messages[0].content.frobnicate() }}"'
  generate 1 "$COPY"
  said "Error: rendering 1 turn(s) through the chat template: the template failed to render them: it calls a method or function, or reads a value, that $OWN_NAME's renderer does not provide; observed: roles: user; error kind UnknownMethod at line " \
    "; the engine answered: " \
    "; fix: report the checkpoint at https://github.com/$OWN_OWNER_REPOSITORY/issues so the renderer learns what its template calls, and meanwhile run with --chat-template off"
  # Read back: with the template off, the same checkpoint answers.
  generate 0 "$COPY" --chat-template off
  passed a_template_calling_an_unknown_method_is_refused
}

# A template that upper-cases every turn renders a completion no longer
# spelled as the example wrote it, so where it starts cannot be found. The lengths and
# the text after the common start are the template engine's rendering (the holes).
a_template_that_rewrites_the_prompt_is_refused() {
  templated upper '.chat_template = "{% for message in messages %}{{ message[\"content\"] | upper }} {% endfor %}{% if add_generation_prompt %}answer :{% endif %}"'
  run 1 tune sft --model "$COPY" --examples "$ROOT/examples.json" --output "$ROOT/upper/adapter.safetensors" \
    --rank 2 --alpha 4 --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 \
    --max-sequence 64 --batch-size 1 --seed 1
  said "Error: locating where the assistant's turn begins: the template does not render the assistant's turn after the prompt, so the completion's tokens cannot be told from the prompt's; observed: the prompt renders to " \
    " bytes and the conversation with the completion to " "; they agree on the first " ", and what follows (\"" \
    "\") does not hold the completion (\"$(jq -r '.examples[0].completion' "$ROOT/examples.json")\"), trimmed or not; it was example 0 of $(jq '.examples | length' "$ROOT/examples.json"); fix: train with --chat-template off, or use the checkpoint's own template"
  [ ! -e "$ROOT/upper/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed a_template_that_rewrites_the_prompt_is_refused
}

# A template that marks only the last turn renders the first assistant turn
# one way when it closes the conversation and another once more turns
# follow, so a conversation example cannot be cut into its turns.
a_template_that_rewrites_earlier_turns_is_refused() {
  templated last '.chat_template = "{% for message in messages %}{% if loop.last %}answer : {% endif %}{{ message[\"content\"] }} {% endfor %}{% if add_generation_prompt %}answer :{% endif %}"'
  printf '%s\n' '{"messages": [{"role": "user", "content": "describe the sea ."}, {"role": "assistant", "content": "the sea is calm ."}, {"role": "user", "content": "describe the sky ."}, {"role": "assistant", "content": "the sky is clear ."}]}' >"$ROOT/talk.jsonl"
  run 1 tune sft --model "$COPY" --examples "$ROOT/talk.jsonl" --output "$ROOT/last/adapter.safetensors" \
    --rank 2 --alpha 4 --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 \
    --max-sequence 64 --batch-size 1 --seed 1
  said "Error: cutting a conversation into its assistant turns: the template renders assistant turn 1 differently once later turns follow it, so its tokens cannot be cut out of the whole conversation; observed: the conversation closed after turn 1 renders to " \
    " bytes and the whole conversation to " "; they agree on the first " \
    "; it was example 0 of 1; fix: write each assistant turn as its own example, its earlier turns as they render after it, or train with --chat-template off"
  [ ! -e "$ROOT/last/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed a_template_that_rewrites_earlier_turns_is_refused
}

an_unknown_reasoning_loss_is_refused() {
  run 2 tune sft --model "$ROOT/chat" --examples "$ROOT/examples.json" --output "$ROOT/loss/adapter.safetensors" \
    --rank 2 --alpha 4 --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 \
    --max-sequence 64 --batch-size 1 --seed 1 --reasoning-loss sometimes
  said "error: invalid value 'sometimes' for '--reasoning-loss <REASONING_LOSS>': reading the reasoning loss: unknown reasoning loss \"sometimes\"; expected keep or mask; observed: --reasoning-loss \"sometimes\"; fix: give --reasoning-loss keep or mask

For more information, try '--help'."
  passed an_unknown_reasoning_loss_is_refused
}

an_unknown_mode_is_refused
an_unreadable_template_is_refused
a_template_of_no_known_form_is_refused
a_template_list_without_a_default_is_refused
a_template_entry_without_text_is_refused
a_template_using_an_undeclared_token_is_refused
a_template_that_does_not_parse_is_refused
a_template_that_raises_is_refused
a_template_calling_an_unknown_method_is_refused
a_template_that_rewrites_the_prompt_is_refused
a_template_that_rewrites_earlier_turns_is_refused
an_unknown_reasoning_loss_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
