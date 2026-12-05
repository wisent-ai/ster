//! Rendering turns through a compiled template, with the tools a request
//! declares when it declares any.

use wisent_errors::Fallible as Result;
use dane::Value;
use tekst::jinja::Value as Jinja;

use super::super::jinja::json::from_json;
use super::super::{Message, Parsed, Turn, structured};
use super::{TEMPLATE_NAME, Template, line};
use crate::failures::{chat as causes, refuse};

impl Template {
    /// Renders `messages`, optionally followed by the marker that opens the
    /// assistant's turn.
    ///
    /// An assistant message whose text carries the format's reasoning or
    /// tool-call markup (docs/guide/models/chat-format.md) is handed to the
    /// template as its parts, as [`Template::render_turns`] hands them;
    /// every other message is its role and text, as it always was.
    pub fn render(&self, messages: &[Message<'_>], add_generation_prompt: bool) -> Result<String> {
        self.render_messages(messages, None, add_generation_prompt)
    }

    /// [`Template::render`] with `tools` — the OpenAI-shaped list of
    /// function declarations — handed to the template as `tools`, as
    /// Transformers' `apply_chat_template(tools=...)` hands them.
    pub fn render_with_tools(
        &self,
        messages: &[Message<'_>],
        tools: &Value,
        add_generation_prompt: bool,
    ) -> Result<String> {
        self.render_messages(messages, Some(tools), add_generation_prompt)
    }

    /// Whether this template reads the `tools` a render may hand it.
    pub fn reads_tools(&self) -> bool {
        self.reads_tools
    }

    fn render_messages(
        &self,
        messages: &[Message<'_>],
        tools: Option<&Value>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let parsed: Vec<Option<Parsed>> = messages
            .iter()
            .map(|message| (message.role == "assistant").then(|| structured(message.content)).flatten())
            .collect();
        let turns: Vec<Turn<'_>> = messages
            .iter()
            .zip(&parsed)
            .map(|(message, parsed)| match parsed {
                Some(parsed) => Turn {
                    role: message.role,
                    content: &parsed.content,
                    reasoning: parsed.reasoning.as_deref(),
                    tool_calls: &parsed.tool_calls,
                },
                None => Turn::from(*message),
            })
            .collect();
        self.render_turns(&turns, tools, add_generation_prompt)
    }

    /// Renders `turns` with their reasoning and tool calls, and `tools` when
    /// given, optionally followed by the marker that opens the assistant's
    /// turn. A render without tools hands the template no `tools` at all.
    pub fn render_turns(
        &self,
        turns: &[Turn<'_>],
        tools: Option<&Value>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let roles: Vec<&str> = turns.iter().map(|turn| turn.role).collect();
        let count = turns.len();
        let messages: Vec<Value> = turns.iter().map(Turn::shown).collect();
        // A token the checkpoint declares none of is undefined, as
        // Transformers hands the template only the tokens it has.
        // fallback: a token the checkpoint declares none of is undefined to the template
        let token = |token: &Option<String>| token.as_deref().map_or(Jinja::Undefined, Jinja::from);
        let mut context = vec![
            ("messages".to_string(), Jinja::from(messages.iter().map(from_json).collect::<Vec<_>>())),
            ("add_generation_prompt".to_string(), Jinja::Bool(add_generation_prompt)),
            ("bos_token".to_string(), token(&self.bos_token)),
            ("eos_token".to_string(), token(&self.eos_token)),
        ];
        if let Some(tools) = tools {
            context.push(("tools".to_string(), from_json(tools)));
        }
        self.environment
            .render(TEMPLATE_NAME, &context)
            .map_err(|error| {
                let cause = if error.kind() == tekst::jinja::ErrorKind::InvalidOperation {
                    &causes::RENDER_REFUSED
                } else {
                    &causes::RENDER_FAILED
                };
                refuse(
                    cause,
                    &[
                        ("count", &count.to_string()),
                        ("roles", &roles.join(", ")),
                        ("kind", &format!("{:?}", error.kind())),
                        ("line", &line(&error)),
                        ("error", &error.to_string()),
                    ],
                )
            })
    }
}
