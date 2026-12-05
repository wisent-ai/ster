//! Conversations with their structure — the tools a request declares, an
//! assistant turn's reasoning and tool calls, the `tool` turns that answer
//! them — rendered through the chat template, and a sampled completion
//! spelled with its markers so the chat format's parser can read it back
//! (docs/guide/models/chat-format.md).

use wisent_errors::Fallible as Result;
use dane::Value;

use crate::chat::{Message, Part, ReasoningLoss, Template, Turn};
use crate::failures::{
    refuse,
    runtime::{
        encode::{CONVERSATION_UNTEMPLATED, TOKENS_NONE},
        generate::UNSPELLABLE,
    },
};

use super::super::Runtime;

impl Runtime {
    /// Whether the applied chat template reads `tools`; false when no
    /// template is applied.
    pub fn template_reads_tools(&self) -> bool {
        self.applied_template().is_some_and(|template| template.reads_tools())
    }

    /// [`Runtime::encode_conversation`] with `tools`, the OpenAI-shaped
    /// list of function declarations, handed to the chat template, which
    /// renders them where the model was trained to read them; refused
    /// without an applied template as a conversation is.
    pub fn encode_conversation_with_tools(
        &self,
        messages: &[Message<'_>],
        tools: &Value,
    ) -> Result<Vec<u32>> {
        self.tokens(&self.conversation_template()?.render_with_tools(messages, tools, true)?, false, "conversation")
    }

    /// `turns` — with their reasoning, tool calls and `tool` turns — and
    /// `tools` when given, rendered by the chat template and ending where
    /// the assistant's next turn begins; refused without an applied
    /// template as a conversation is.
    pub fn encode_turns(&self, turns: &[Turn<'_>], tools: Option<&Value>) -> Result<Vec<u32>> {
        self.tokens(&self.conversation_template()?.render_turns(turns, tools, true)?, false, "conversation")
    }

    /// A conversation a supervised example is, tokenized: its ids, and for
    /// each id whether the loss predicts it. Every assistant turn's tokens
    /// are targets, its closing marker included; its reasoning's are when
    /// `reasoning` keeps them. Each piece of the render is tokenized alone,
    /// so no token straddles a turn's edge. The first token has nothing
    /// before it to be predicted from, so it is never a target.
    pub fn encode_dialogue(
        &self,
        turns: &[Turn<'_>],
        tools: Option<&Value>,
        reasoning: ReasoningLoss,
    ) -> Result<(Vec<u32>, Vec<bool>)> {
        let pieces = self.conversation_template()?.pieces(turns, tools)?;
        let mut ids = Vec::new();
        let mut targets = Vec::new();
        for piece in &pieces {
            let target = match piece.part {
                Part::Context => false,
                Part::Answer => true,
                Part::Reasoning => reasoning == ReasoningLoss::Keep,
            };
            let what = if target { "assistant turn" } else { "conversation" };
            // A piece the tokenizer reads as nothing (whitespace a word-level
            // tokenizer drops) adds no id; the whole needs one target, below.
            let piece_ids = self.tokenize(&piece.text, false, what)?;
            targets.extend(std::iter::repeat_n(target, piece_ids.len()));
            ids.extend(piece_ids);
        }
        if let Some(first) = targets.first_mut() {
            *first = false;
        }
        if !targets.contains(&true) {
            let rendered: String = pieces.iter().map(|piece| piece.text.as_str()).collect();
            return Err(refuse(
                &TOKENS_NONE,
                &[("what", "assistant turn"), ("text", &format!("{rendered:?}"))],
            ));
        }
        Ok((ids, targets))
    }

    /// `tokens`, a sampled assistant turn, as text with every special token
    /// spelled — so the chat format's parser reads reasoning and tool-call
    /// markers a checkpoint marks special — less the end-of-sequence token
    /// that ended it.
    pub fn spell_turn(&self, tokens: &[u32]) -> Result<String> {
        let tokens = match tokens.split_last() {
            Some((last, before)) if self.eos_tokens.contains(last) => before,
            _ => tokens,
        };
        self.spell_kept(tokens)
    }

    /// `tokens` as text with every special token spelled.
    pub fn spell_kept(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer.decode(tokens, false).map_err(|error| {
            refuse(
                &UNSPELLABLE,
                &[
                    ("tokens", &format!("{tokens:?}")),
                    ("vocabulary", &self.tokenizer.get_vocab_size(true).to_string()),
                    ("error", &error.to_string()),
                ],
            )
        })
    }

    /// The applied template, or the refusal of a conversation without one.
    fn conversation_template(&self) -> Result<&Template> {
        self.applied_template().ok_or_else(|| {
            refuse(&CONVERSATION_UNTEMPLATED, &[("status", self.chat_status.label())])
        })
    }
}
