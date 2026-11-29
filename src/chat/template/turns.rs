//! A whole conversation cut into the pieces a loss tells apart: the context
//! the model reads, each assistant turn it learns to write, and the
//! reasoning inside a turn a run may read without learning.
//!
//! The conversation is rendered once, closed, and each assistant turn is
//! located in it the way [`Template::example`] locates a completion: the
//! render of the turns before it with the generation prompt opened is where
//! the turn starts when the closed render begins with it, and otherwise the
//! turn's own first text is searched for past the part both renders agree
//! on. The turn ends where the render closed after it ends, which keeps its
//! end-of-turn marker in the loss. A template that renders an earlier turn
//! differently once later turns follow it (one that drops past reasoning,
//! for example) leaves no single rendering to cut, and is refused.

use wisent_errors::Fallible as Result;
use dane::Value;

use super::super::{Parsed, Turn};
use super::{Template, common_prefix};
use crate::failures::{chat as causes, refuse};

/// What a piece of a rendered conversation is to the loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Read, never a target: every turn but the assistant's, and markers
    /// that open the assistant's.
    Context,
    /// An assistant turn's own tokens, its closing marker included.
    Answer,
    /// The reasoning text inside an assistant turn.
    Reasoning,
}

/// One run of the rendered text and what it is to the loss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    pub text: String,
    pub part: Part,
}

impl Template {
    /// `turns` rendered closed, with `tools` when given, cut into pieces in
    /// order; joined they are the render. Empty pieces are left out.
    pub fn pieces(&self, turns: &[Turn<'_>], tools: Option<&Value>) -> Result<Vec<Piece>> {
        let full = self.render_turns(turns, tools, false)?;
        let mut pieces = Vec::new();
        let mut cursor = 0;
        for (index, turn) in turns.iter().enumerate() {
            if turn.role != "assistant" {
                continue;
            }
            let head = self.render_turns(&turns[..index], tools, true)?;
            let closed = self.render_turns(&turns[..=index], tools, false)?;
            let start = start_of(&head, &closed, turn)?;
            if !full.starts_with(&closed) || start < cursor {
                return Err(refuse(
                    &causes::TURNS_UNSTABLE,
                    &[
                        ("turn", &index.to_string()),
                        ("closed", &closed.len().to_string()),
                        ("full", &full.len().to_string()),
                        ("agreed", &common_prefix(&closed, &full).to_string()),
                    ],
                ));
            }
            push(&mut pieces, &full[cursor..start], Part::Context);
            let answer = &full[start..closed.len()];
            let reasoning = turn
                .reasoning
                .filter(|reasoning| !reasoning.is_empty())
                .and_then(|reasoning| answer.find(reasoning).map(|at| (at, at + reasoning.len())));
            match reasoning {
                Some((from, to)) => {
                    push(&mut pieces, &answer[..from], Part::Answer);
                    push(&mut pieces, &answer[from..to], Part::Reasoning);
                    push(&mut pieces, &answer[to..], Part::Answer);
                }
                // A template that renders no reasoning leaves the turn whole.
                None => push(&mut pieces, answer, Part::Answer),
            }
            cursor = closed.len();
        }
        push(&mut pieces, &full[cursor..], Part::Context);
        Ok(pieces)
    }

    /// [`Template::example`] of a completion read as its parts: the prompt
    /// side is every piece before the assistant's turn, the completion side
    /// the turn to the end.
    pub(super) fn structured_example(
        &self,
        system: Option<&str>,
        prompt: &str,
        parsed: &Parsed,
    ) -> Result<(String, String)> {
        let mut turns: Vec<Turn<'_>> = system
            .map(|content| Turn { role: "system", content, reasoning: None, tool_calls: &[] })
            .into_iter()
            .collect();
        turns.push(Turn { role: "user", content: prompt, reasoning: None, tool_calls: &[] });
        turns.push(Turn {
            role: "assistant",
            content: &parsed.content,
            reasoning: parsed.reasoning.as_deref(),
            tool_calls: &parsed.tool_calls,
        });
        let pieces = self.pieces(&turns, None)?;
        let split = pieces
            .iter()
            .position(|piece| piece.part != Part::Context)
            // fallback: pieces that are all context split after the last one.
            .unwrap_or(pieces.len());
        let side = |range: &[Piece]| range.iter().map(|piece| piece.text.as_str()).collect::<String>();
        Ok((side(&pieces[..split]), side(&pieces[split..])))
    }
}

/// Appends `text` as a `part` piece, unless it is empty.
fn push(pieces: &mut Vec<Piece>, text: &str, part: Part) {
    if !text.is_empty() {
        pieces.push(Piece { text: text.to_owned(), part });
    }
}

/// Where `turn` begins in `closed`, the conversation closed after it, given
/// `head`, the turns before it with the generation prompt opened.
fn start_of(head: &str, closed: &str, turn: &Turn<'_>) -> Result<usize> {
    if closed.len() > head.len() && closed.starts_with(head) {
        return Ok(head.len());
    }
    let agreed = common_prefix(head, closed);
    let own = [turn.reasoning, Some(turn.content), turn.tool_calls.first().map(|call| call.name.as_str())]
        .into_iter()
        .flatten()
        .find(|text| !text.trim().is_empty())
        // fallback: a turn with no reasoning, content or call name has no text of its own.
        .unwrap_or_default();
    let after = &closed[agreed..];
    let found = (!own.is_empty())
        .then(|| after.find(own).or_else(|| after.find(own.trim())))
        .flatten();
    match found {
        Some(offset) => Ok(agreed + offset),
        None => Err(refuse(
            &causes::BOUNDARY_ABSENT,
            &[
                ("head", &head.len().to_string()),
                ("full", &closed.len().to_string()),
                ("agreed", &agreed.to_string()),
                ("after", after),
                ("completion", own),
            ],
        )),
    }
}
