//! How constraining a continuation to a grammar fails
//! (src/runtime/infer/grammar): a pattern in syntax the compiler does not
//! read, a JSON schema keyword no token mask can enforce or a schema that is
//! not one, a grammar too large to hold, and a forced tool call the request
//! does not declare.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static PATTERN_UNREADABLE: Cause = Cause {
    id: "pattern-unreadable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the pattern {pattern}",
    cause: "{why} at character {at}",
    observed: "{pattern}",
    remedy: "write the pattern with literals, ., classes such as [a-z] and [^\"], \\d \\w \\s and their capitals, groups (...) and (?:...), |, and the repeats *, +, ? and {n,m}; backreferences and lookaround have no token mask",
    test: "tests/runtime/grammar.sh::an_unreadable_pattern_is_refused",
};

pub static SCHEMA_UNSUPPORTED: Cause = Cause {
    id: "schema-unsupported",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the JSON schema",
    cause: "{keyword} at {path} {why}",
    observed: "{path}: {value}",
    remedy: "constrain the answer with type, properties, required, items, minItems, maxItems, enum, const, minLength, maxLength, pattern, anyOf, oneOf and local $ref, and check what the schema leaves out on the answer; a value of any shape (true, no type, no items, json_object, a tool without parameters) nests as deep as the host declares in STER_JSON_DEPTH",
    test: "tests/runtime/grammar.sh::a_schema_keyword_without_a_mask_is_refused",
};

pub static SCHEMA_MALFORMED: Cause = Cause {
    id: "schema-malformed",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the JSON schema",
    cause: "{path} is {value}, and it must be {expected}",
    observed: "{path}: {value}",
    remedy: "give {path} as {expected}",
    test: "tests/runtime/grammar.sh::a_malformed_schema_is_refused",
};

pub static GRAMMAR_TOO_LARGE: Cause = Cause {
    id: "grammar-too-large",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "compiling the grammar {pattern}",
    cause: "its repeats unroll to more than {limit} states, more than a state index names",
    observed: "more than {limit} states",
    remedy: "bound the repeats lower, or leave a bound open (* or {n,}) instead of spelling a large one out",
    test: "tests/runtime/grammar.sh::a_pattern_past_the_state_limit_is_refused",
};

pub static TOOL_UNDECLARED: Cause = Cause {
    id: "tool-undeclared",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "forcing the tool call {name}",
    cause: "tool_choice names the function {name}, and the request's tools declare {declared}",
    observed: "tool_choice: {name}; tools: {declared}",
    remedy: "name one of the functions the request declares in tools, or declare {name} there",
    test: "tests/serve/structured.sh::a_forced_tool_the_request_lacks_is_refused",
};

/// Constraining what a continuation may say: `ster generate --json-schema`
/// and `--regex`, and `ster serve`'s `response_format` and `tool_choice`.
pub static GRAMMAR: Operation = Operation {
    id: "ster.grammar",
    entries: &[],
    uses: &[],
    summary: "compile a JSON schema or a pattern to an automaton over characters, and at every draw leave only the tokens whose text keeps the answer inside it, an end of sequence only once the answer is whole",
    docs: DOCS,
    warnings: &[],
    causes: &[&PATTERN_UNREADABLE, &SCHEMA_UNSUPPORTED, &SCHEMA_MALFORMED, &GRAMMAR_TOO_LARGE, &TOOL_UNDECLARED],
};
