//! How the generation engine fails (src/runtime/infer/engine): the width
//! and the key-value pool it is declared with, and a request no pool of
//! that size could ever hold.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::generate::GENERATE;

pub static ROWS_NONE: Cause = Cause {
    id: "rows-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "declaring the generation engine",
    cause: "the engine samples at least one continuation per forward pass",
    observed: "{flag} {rows}",
    remedy: "give {flag} at least 1",
    test: "tests/serve/serve.sh::no_batch_row_is_refused_before_the_model_loads",
};

pub static POOL_EMPTY: Cause = Cause {
    id: "pool-empty",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "declaring the generation engine's key-value pool",
    cause: "the key-value pool holds blocks of tokens, so it needs at least one block of at least one token",
    observed: "--kv-block-tokens {block_tokens}; --kv-blocks {blocks}",
    remedy: "give --kv-block-tokens and --kv-blocks each at least 1",
    test: "tests/serve/serve.sh::an_empty_pool_is_refused_before_the_model_loads",
};

pub static REQUEST_UNFIT: Cause = Cause {
    id: "request-unfit",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "admitting a continuation of {prompt} prompt tokens to the generation engine",
    cause: "its prompt and its longest continuation span {need} blocks of {block_tokens} tokens, and the whole pool holds {blocks}, so it could never be admitted",
    observed: "prompt: {prompt} tokens; up to {sampled} sampled; --kv-block-tokens {block_tokens}; --kv-blocks {blocks}",
    remedy: "give --kv-blocks at least {need}, larger --kv-block-tokens, or ask for fewer tokens",
    test: "tests/serve/serve.sh::a_request_no_pool_could_hold_is_refused",
};

/// The engine every batched continuation runs through: GRPO's rollouts
/// and `ster serve`.
pub static ENGINE: Operation = Operation {
    id: "ster.runtime.engine",
    entries: &[],
    uses: &[&GENERATE],
    summary: "sample many continuations through one engine: rows admitted as rows finish, their keys and values in a declared pool of blocks shared by rows of one prompt",
    docs: DOCS,
    warnings: &[],
    causes: &[&ROWS_NONE, &POOL_EMPTY, &REQUEST_UNFIT],
};
