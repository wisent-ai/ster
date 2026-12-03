//! Constrained decoding: a continuation that may only say what a pattern or
//! a JSON schema admits (docs/guide/serving/structured.md).
//!
//! The pattern compiles to an automaton over characters ([`pattern`]); a
//! schema is first written as such a pattern ([`schema`]). Every token of
//! the vocabulary is spelled once per runtime ([`TokenTable`]), and at
//! every draw the logits of each token whose text would leave the answer
//! outside the automaton are set to minus infinity before the sampler sees
//! them, so the draw, its log-probability and whatever it reports all come
//! from the distribution restricted to the tokens the grammar admits. An end
//! of sequence is admitted only once the answer so far is a whole match, and
//! is all that is admitted when nothing can follow one.
//!
//! The mask of each set of automaton states is computed once per request
//! and kept, so the states a JSON answer passes through again — every
//! string's characters, every number's digits — cost a lookup.
//!
//! A token whose text is not whole characters (a byte of a character split
//! across tokens) or is empty, and every special token but an end of
//! sequence, is never admitted inside a grammar: its text cannot be walked
//! through an automaton over characters. A model whose vocabulary spells
//! some character only in byte pieces cannot write that character in a
//! constrained answer.

pub mod pattern;
pub mod schema;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use dane::Value;
use wisent_errors::Fallible as Result;

use crate::failures::{refuse, runtime::grammar::TOOL_UNDECLARED};
use crate::runtime::Runtime;
pub use pattern::Pattern;

/// Every token of a vocabulary spelled twice: as the text it is when it
/// begins an answer, and as the text it adds after another token. `None`
/// for a special token or a piece that is not whole characters.
///
/// The two differ wherever a decoder treats the start of a text apart:
/// SentencePiece's `▁the` is `the` at the start and ` the` after a token,
/// and a word-level vocabulary decoded without a decoder joins its words
/// with spaces, `the` first and ` the` after. A byte-level vocabulary
/// spells a token the same either way.
#[derive(Debug)]
pub struct TokenTable {
    leading: Vec<Option<Box<str>>>,
    following: Vec<Option<Box<str>>>,
}

/// `text` as a mask walks it: `None` when empty or not whole characters.
fn walkable(text: String) -> Option<Box<str>> {
    (!text.is_empty() && !text.contains('\u{FFFD}')).then(|| text.into_boxed_str())
}

impl TokenTable {
    /// The table of `tokenizer`: a token leading is it decoded alone, a
    /// token following is what decoding it after an ordinary token adds.
    fn of(tokenizer: &tokenizery::Tokenizer) -> Self {
        let special: HashSet<u32> = tokenizer
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| *id)
            .collect();
        let anchor = tokenizer
            .encode("a", false)
            // discarded: a tokenizer that cannot encode or decode an anchor has none
            .ok()
            .and_then(|encoding| encoding.get_ids().first().copied());
        // discarded: a token that does not decode alone is none
        let before = anchor.and_then(|anchor| tokenizer.decode(&[anchor], false).ok());
        let size = tokenizer.get_vocab_size(true) as u32;
        let mut leading = Vec::with_capacity(size as usize);
        let mut following = Vec::with_capacity(size as usize);
        for id in 0..size {
            if special.contains(&id) {
                leading.push(None);
                following.push(None);
                continue;
            }
            // discarded: a token that does not decode alone is none
            let alone = tokenizer.decode(&[id], false).ok();
            let after = match (anchor, &before) {
                (Some(anchor), Some(before)) => tokenizer
                    .decode(&[anchor, id], false)
                    // discarded: a pair that does not decode is none
                    .ok()
                    .and_then(|both| both.strip_prefix(before.as_str()).map(str::to_owned)),
                _ => None,
            };
            // fallback: a decoder that rewrites the anchor beside the token
            // spells the token after another as it spells it alone.
            following.push(after.or_else(|| alone.clone()).and_then(walkable));
            leading.push(alone.and_then(walkable));
        }
        Self { leading, following }
    }

    /// The texts tokens have at the start of an answer, or after a token.
    fn texts(&self, first: bool) -> &[Option<Box<str>>] {
        if first { &self.leading } else { &self.following }
    }
}

/// A grammar on one runtime: the automaton, the vocabulary spelled, the
/// ends of sequence, and the masks computed so far, by whether the answer
/// is still empty and the state set.
pub struct Grammar {
    pattern: Arc<Pattern>,
    table: Arc<TokenTable>,
    ends: BTreeSet<u32>,
    masks: Mutex<HashMap<(bool, Vec<u32>), Arc<Mask>>>,
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Grammar").field("pattern", &self.pattern.source()).finish()
    }
}

/// What one set of states admits: the tokens whose text goes on inside the
/// automaton, and whether the text so far is a whole match.
#[derive(Debug)]
struct Mask {
    tokens: Vec<u32>,
    whole: bool,
}

impl Grammar {
    fn mask(&self, first: bool, set: &[u32]) -> Arc<Mask> {
        let key = (first, set.to_vec());
        // fallback: a poisoned cache is only a cache; its entries are whole.
        let mut masks = self.masks.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(mask) = masks.get(&key) {
            return Arc::clone(mask);
        }
        let tokens = self
            .table
            .texts(first)
            .iter()
            .enumerate()
            .filter_map(|(id, text)| {
                let text = text.as_deref()?;
                self.pattern.advance(set, text).map(|_| id as u32)
            })
            .collect();
        let mask = Arc::new(Mask { tokens, whole: self.pattern.accepts(set) });
        masks.insert(key, Arc::clone(&mask));
        mask
    }
}

/// One continuation's place in its grammar.
#[derive(Debug)]
pub struct Constraint {
    grammar: Arc<Grammar>,
    set: Vec<u32>,
    /// Whether no token has been drawn yet, so the next one begins the answer.
    first: bool,
}

impl Constraint {
    pub fn new(grammar: Arc<Grammar>) -> Self {
        let set = grammar.pattern.start();
        Self { grammar, set, first: true }
    }

    /// `values`, a row of logits, with every token the grammar does not
    /// admit next set to minus infinity.
    pub fn restrict(&self, values: &mut [f32]) {
        let mask = self.grammar.mask(self.first, &self.set);
        let mut kept: Vec<u32> = mask.tokens.clone();
        if mask.whole || mask.tokens.is_empty() {
            // A whole answer may end; one nothing can follow must, and so
            // must one the vocabulary cannot carry on (no token's text
            // continues it), rather than stand with every token refused.
            kept.extend(self.grammar.ends.iter().copied());
        }
        if kept.is_empty() {
            // fallback: a model that names no end of sequence leaves the
            // draw unrestricted rather than with nothing to draw.
            return;
        }
        let mut restricted = vec![f32::NEG_INFINITY; values.len()];
        for token in kept {
            if let Some(value) = values.get(token as usize) {
                restricted[token as usize] = *value;
            }
        }
        values.copy_from_slice(&restricted);
    }

    /// The constraint after `token` was drawn.
    pub fn advance(&mut self, token: u32) {
        if self.grammar.ends.contains(&token) {
            return;
        }
        let text = self.grammar.table.texts(self.first).get(token as usize).and_then(|text| text.as_deref());
        self.first = false;
        // fallback: a token the mask did not admit (drawn by an unrestricted
        // fallback draw) leaves no state, so only an end follows.
        self.set = text.and_then(|text| self.grammar.pattern.advance(&self.set, text)).unwrap_or_default();
    }
}

/// What a caller asks a continuation to say.
#[derive(Debug, Clone)]
pub enum Shape {
    /// Text the pattern matches whole.
    Pattern(String),
    /// Compact JSON the schema admits.
    Schema(Value),
    /// Any JSON object.
    Object,
}

impl Shape {
    /// The shape compiled, refused when its pattern or schema cannot be.
    pub fn compile(&self) -> Result<Arc<Pattern>> {
        let source = match self {
            Self::Pattern(source) => source.clone(),
            Self::Schema(schema) => schema::pattern_of(schema)?,
            Self::Object => schema::any_object("json_object", "#", &Value::String("json_object".to_owned()))?,
        };
        Pattern::compile(&source).map(Arc::new)
    }
}

/// The pattern of exactly one call, in the Wisent chat format's
/// `<tool_call>` block, to one of `tools` (OpenAI's `tools` list), `named`
/// when the request forces that one, refused when it declares none so named.
pub fn tool_call(tools: &Value, named: Option<&str>) -> Result<Shape> {
    let declared: Vec<(&str, Option<&Value>)> = tools
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| {
                    let function = tool.get("function")?;
                    Some((function.get("name")?.as_str()?, function.get("parameters")))
                })
                .collect()
        })
        // fallback: a grammar with no such list has none
        .unwrap_or_default();
    let chosen: Vec<&(&str, Option<&Value>)> = match named {
        Some(name) => {
            let found: Vec<_> = declared.iter().filter(|(declared, _)| *declared == name).collect();
            if found.is_empty() {
                let names: Vec<&str> = declared.iter().map(|(name, _)| *name).collect();
                return Err(refuse(&TOOL_UNDECLARED, &[("name", name), ("declared", &names.join(", "))]));
            }
            found
        }
        None if declared.is_empty() => {
            return Err(refuse(&TOOL_UNDECLARED, &[("name", "required"), ("declared", "no function with a name")]));
        }
        None => declared.iter().collect(),
    };
    let mut calls = Vec::with_capacity(chosen.len());
    for (name, parameters) in chosen {
        let arguments = match parameters {
            Some(parameters) => schema::pattern_of(parameters)?,
            None => schema::any_object("parameters", "#", &Value::String((*name).to_owned()))?,
        };
        let name = pattern::literal(&Value::String((*name).to_owned()).to_string());
        calls.push(format!(r#"\{{"name":{name},"arguments":{arguments}\}}"#));
    }
    let open = pattern::literal(crate::chat::format::CALL_OPEN);
    let close = pattern::literal(crate::chat::format::CALL_CLOSE);
    Ok(Shape::Pattern(format!("{open}\\n({})\\n{close}", calls.join("|"))))
}

impl Runtime {
    /// `pattern` on this runtime: its vocabulary spelled (once per runtime)
    /// and its ends of sequence.
    pub fn grammar(&self, pattern: Arc<Pattern>) -> Arc<Grammar> {
        let table = Arc::clone(self.tokens.get_or_init(|| Arc::new(TokenTable::of(&self.tokenizer))));
        Arc::new(Grammar { pattern, table, ends: self.eos_tokens.clone(), masks: Mutex::new(HashMap::new()) })
    }
}
