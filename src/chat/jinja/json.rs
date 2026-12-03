//! `tojson` as Transformers' renderer defines it, so a chat template writes
//! the same JSON under Ster as under `apply_chat_template`, and the bridge
//! between the JSON a render is handed and the template's own values.
//!
//! Transformers replaces Jinja's own filter with `json.dumps(x,
//! ensure_ascii=False, indent=indent, separators=separators,
//! sort_keys=sort_keys)` (`_compile_jinja_template` in
//! https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/utils/chat_template_utils.py).
//! Python's default separators are `", "` and `": "` without an indent and
//! `","` and `": "` with one, and nothing is escaped for HTML.

use std::rc::Rc;

use dane::{Map, Number, Value as Json};
use tekst::jinja::{Error, ErrorKind, Value};

/// A JSON value as the template's value; a mapping keeps its order.
pub(crate) fn from_json(value: &Json) -> Value {
    match value {
        Json::Null => Value::None,
        Json::Bool(flag) => Value::Bool(*flag),
        Json::Number(number) => match number.as_i64() {
            Some(integer) => Value::Int(integer),
            // fallback: a number past i64 is a float, as Python reads it past its range only for floats.
            None => Value::Float(number.as_f64().unwrap_or(f64::NAN)),
        },
        Json::String(text) => Value::from(text.as_str()),
        Json::Array(items) => Value::from(items.iter().map(from_json).collect::<Vec<_>>()),
        Json::Object(fields) => Value::Map(Rc::new(fields.iter().map(|(key, value)| (Value::from(key.as_str()), from_json(value))).collect())),
    }
}

/// The template's value as JSON, as Python's `json.dumps` reads it.
fn to_json(value: &Value) -> Result<Json, Error> {
    let refuse = |kind: &str| Error::new(ErrorKind::InvalidOperation, format!("cannot serialize a {kind} to JSON"));
    Ok(match value {
        Value::None => Json::Null,
        Value::Bool(flag) => Json::Bool(*flag),
        Value::Int(integer) => Json::Number(Number::from(*integer)),
        Value::Float(number) => Number::from_f64(*number).map(Json::Number).ok_or_else(|| refuse("non-finite float"))?,
        Value::Str(text) => Json::String(text.to_string()),
        Value::List(items) | Value::Tuple(items) => Json::Array(items.iter().map(to_json).collect::<Result<_, _>>()?),
        Value::Map(entries) => {
            let mut fields = Map::new();
            for (key, value) in entries.iter() {
                // Python writes a non-string key as its text.
                let key = match key {
                    Value::Str(text) => text.to_string(),
                    other => other.to_string(),
                };
                fields.insert(key, to_json(value)?);
            }
            Json::Object(fields)
        }
        other => return Err(refuse(other.kind())),
    })
}

/// `value | tojson` or `value | tojson(indent=n)`.
pub(crate) fn tojson(value: &Value, positional: &[Value], keywords: &[(String, Value)]) -> Result<Value, Error> {
    let indent = match positional.first().or_else(|| keywords.iter().find(|(name, _)| name == "indent").map(|(_, value)| value)) {
        None | Some(Value::None) => None,
        // fallback: a negative width indents by none
        Some(Value::Int(width)) => Some(usize::try_from(*width).unwrap_or(0)),
        Some(other) => return Err(Error::new(ErrorKind::InvalidOperation, format!("tojson's indent is a {}, not an integer", other.kind()))),
    };
    if let Some((name, _)) = keywords.iter().find(|(name, _)| name != "indent") {
        return Err(Error::new(ErrorKind::InvalidOperation, format!("tojson takes no argument {name}")));
    }
    let document = to_json(value)?;
    Ok(Value::from(match indent {
        // Python's pretty form: a newline and the indent before every
        // member, `","` and `": "` between them.
        Some(width) => dane::json::to_indented(&document, &" ".repeat(width)),
        // Python's separators without an indent: a space after every comma
        // and after every colon.
        None => dane::json::to_spaced(&document),
    }))
}
