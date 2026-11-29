//! What a request is asked: a chat request's `messages` and `tools` with
//! its `response_format`, or a text request's `prompt`.

use super::*;

/// `tools`, unless `tool_choice` turns them off, and the call a forcing
/// `tool_choice` holds the answer to: one call to any declared function
/// (`required`), or to the one it names.
pub(super) fn tools(route: Route, fields: &Map<String, Value>) -> Result<(Option<Value>, Option<Shape>), Answer> {
    if !asks(fields.get("tools")) {
        return Ok((None, None));
    }
    let tools = fields["tools"].clone();
    let refused = |fault| Answer::refused(fault, Answer::BAD_REQUEST);
    match fields.get("tool_choice") {
        None | Some(Value::Null) => Ok((Some(tools), None)),
        Some(Value::String(choice)) if choice == "auto" => Ok((Some(tools), None)),
        Some(Value::String(choice)) if choice == "none" => Ok((None, None)),
        Some(Value::String(choice)) if choice == "required" => {
            let forced = grammar::tool_call(&tools, None).map_err(refused)?;
            Ok((Some(tools), Some(forced)))
        }
        Some(choice) => {
            let named = choice.get("function").and_then(|function| function.get("name")).and_then(Value::as_str);
            match named {
                Some(name) if choice.get("type").and_then(Value::as_str) == Some("function") => {
                    let forced = grammar::tool_call(&tools, Some(name)).map_err(refused)?;
                    Ok((Some(tools), Some(forced)))
                }
                _ => Err(unsupported(route, "tool_choice", "a choice other than auto, none, required or one named function", choice)),
            }
        }
    }
}

/// `response_format`: absent, null or `text` shapes nothing; `json_object`
/// is any JSON object; `json_schema` the compact JSON its `schema` admits;
/// and Ster's `regex` the text its `pattern` matches whole.
pub(super) fn response_format(fields: &Map<String, Value>) -> Result<Option<Shape>, String> {
    let format = match fields.get("response_format") {
        None | Some(Value::Null) => return Ok(None),
        Some(format) => format,
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(Shape::Object)),
        Some("json_schema") => match format.get("json_schema").and_then(|named| named.get("schema")) {
            Some(schema) => Ok(Some(Shape::Schema(schema.clone()))),
            None => Err(format!("response_format is {format}, and a json_schema format holds its schema at json_schema.schema")),
        },
        Some("regex") => match format.get("pattern").and_then(Value::as_str) {
            Some(pattern) => Ok(Some(Shape::Pattern(pattern.to_owned()))),
            None => Err(format!("response_format is {format}, and a regex format holds its pattern as text at pattern")),
        },
        _ => Err(format!("response_format is {format}, not a type of text, json_object, json_schema or regex")),
    }
}

/// A chat request's messages: each a role, its text — a string or a list
/// of text and image parts — and an assistant's earlier tool calls.
pub(super) fn messages(route: Route, fields: &Map<String, Value>) -> Result<Vec<Turn>, String> {
    let Some(Value::Array(messages)) = fields.get("messages") else {
        return Err(format!("{} names no list of messages", route.path()));
    };
    if messages.is_empty() {
        return Err("messages is an empty list".to_owned());
    }
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            let unread = || format!("message {index} is {message}, not a role with text, image parts or tool calls");
            let role = message.get("role").and_then(Value::as_str).ok_or_else(unread)?;
            let calls = match message.get("tool_calls") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Array(calls)) => calls
                    .iter()
                    .map(ToolCall::from_openai)
                    .collect::<Result<Vec<_>, String>>()
                    .map_err(|why| format!("message {index} carries a tool call that is none: {why}"))?,
                Some(_) => return Err(unread()),
            };
            let mut content = String::new();
            let mut images = Vec::new();
            match message.get("content") {
                Some(Value::String(text)) => content.push_str(text),
                None | Some(Value::Null) if !calls.is_empty() => {}
                Some(Value::Array(parts)) => {
                    for part in parts {
                        match (part.get("type").and_then(Value::as_str), part.get("text"), part.get("image_url")) {
                            (Some("text"), Some(Value::String(text)), _) => content.push_str(text),
                            (Some("image_url"), _, Some(Value::String(url))) => images.push(url.clone()),
                            (Some("image_url"), _, Some(image)) => match image.get("url").and_then(Value::as_str) {
                                Some(url) => images.push(url.to_owned()),
                                None => return Err(unread()),
                            },
                            _ => return Err(unread()),
                        }
                    }
                }
                _ => return Err(unread()),
            }
            let reasoning = match message.get("reasoning_content") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => Some(text.clone()),
                Some(_) => return Err(unread()),
            };
            Ok(Turn { role: role.to_owned(), content, reasoning, calls, images })
        })
        .collect()
}

/// A text request's prompt: a string, or a list holding one.
pub(super) fn text(route: Route, fields: &Map<String, Value>) -> Result<String, String> {
    match fields.get("prompt") {
        Some(Value::String(prompt)) => Ok(prompt.clone()),
        Some(Value::Array(prompts)) => match prompts.as_slice() {
            [Value::String(prompt)] => Ok(prompt.clone()),
            _ => Err(format!("prompt is a list of {} entries; this server answers one prompt per request", prompts.len())),
        },
        _ => Err(format!("{} names no prompt text", route.path())),
    }
}
