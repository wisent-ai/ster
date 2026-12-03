//! A JSON schema written as a pattern of the answers it admits, in compact
//! JSON (no whitespace between tokens), so a mask over the pattern leaves
//! a model only answers the schema admits.
//!
//! What a pattern can say is what a schema's structure says: `type`
//! (`string`, `number`, `integer`, `boolean`, `null`, `array`, `object`,
//! or a list of them), `properties` written in the order the schema lists
//! them, `required` (the others may be left out), `items`, `minItems`,
//! `maxItems`, `enum`, `const`, `minLength`, `maxLength`, `pattern`,
//! `anyOf`, `oneOf` (read as `anyOf`: which one alternative matches is not
//! a property of the text), and `$ref` to `#`, `#/$defs/…` or
//! `#/definitions/…` that does not recurse. Annotations (`title`,
//! `description`, `default`, `examples`, `$schema`, `$id`, `$comment`,
//! `deprecated`, `readOnly`, `writeOnly`) say nothing of the text and are
//! read past.
//!
//! An object with `properties` admits only those, as OpenAI's strict
//! structured outputs do; `additionalProperties` absent or false says so,
//! anything else is refused. A value of any shape (`true`, `{}`, an object
//! with no `properties`, an array with no `items`) is any JSON value
//! nested as many arrays or objects deep as the host declares in
//! `STER_JSON_DEPTH` ([`DEPTH_DECLARATION`]): unbounded nesting is not
//! regular, and a host that declares no depth has such a value refused.
//! Every keyword whose condition no automaton over
//! characters checks — numeric bounds, `format`, `uniqueItems`, `not`,
//! `allOf`, `patternProperties`, recursion — is refused by name rather than
//! left unenforced.

use dane::{Map, Value};
use wisent_errors::Fallible as Result;

use super::pattern::literal;
use crate::failures::{
    refuse,
    runtime::grammar::{SCHEMA_MALFORMED, SCHEMA_UNSUPPORTED},
};

/// The host's declaration of how deep a value of any shape nests arrays
/// and objects. Each level repeats the one under it four times in the
/// pattern, so the automaton grows fourfold a level: the host that serves
/// the answers says how deep it lets them go.
pub const DEPTH_DECLARATION: &str = "STER_JSON_DEPTH";

/// The depth the host declares in [`DEPTH_DECLARATION`], refused naming
/// the value of any shape at `path` that needs it when none is declared.
fn declared_depth(keyword: &str, path: &str, value: &Value) -> Result<usize> {
    // discarded: the refusal names the variable not set, all std::env::var says
    let declared = std::env::var(DEPTH_DECLARATION).map_err(|_| {
        unsupported(keyword, path, &format!("is a value of any shape, which nests as many arrays or objects deep as {DEPTH_DECLARATION} declares, and this host declares no depth"), value)
    })?;
    // discarded: the refusal names the value, all the parse knew
    declared.trim().parse::<usize>().map_err(|_| {
        unsupported(keyword, path, &format!("is a value of any shape, and {DEPTH_DECLARATION} declares {declared}, which is no whole number of levels"), value)
    })
}

/// One character of a JSON string's text: anything but a quote, a
/// backslash or a control character, or an escape.
const STRING_CHARACTER: &str = r#"([^"\\\x00-\x1F]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})"#;
const NUMBER: &str = r"(-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?)";
const INTEGER: &str = r"(-?(0|[1-9][0-9]*))";

/// Keywords that describe and do not constrain.
const ANNOTATIONS: [&str; 12] = [
    "title",
    "description",
    "default",
    "examples",
    "$schema",
    "$id",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$defs",
    "definitions",
];

/// Keywords written into the pattern.
const ENFORCED: [&str; 15] = [
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "enum",
    "const",
    "minLength",
    "maxLength",
    "pattern",
    "anyOf",
    "oneOf",
    "$ref",
];

/// A JSON string of any text.
fn any_string() -> String {
    format!("(\"{STRING_CHARACTER}*\")")
}

/// Any JSON value nested at most `depth` arrays or objects deep.
fn any(depth: usize) -> String {
    let scalar = format!("{}|{NUMBER}|true|false|null", any_string());
    if depth == 0 {
        return format!("({scalar})");
    }
    let inner = any(depth - 1);
    let key = any_string();
    format!(r"({scalar}|\[({inner}(,{inner})*)?\]|\{{({key}:{inner}(,{key}:{inner})*)?\}})")
}

/// Any JSON object, its values nested one level less deep than the host
/// declares; `keyword`, `path` and `value` name what asked for it when the
/// host declares no depth.
pub(super) fn any_object(keyword: &str, path: &str, value: &Value) -> Result<String> {
    let depth = declared_depth(keyword, path, value)?;
    let inner = any(depth.saturating_sub(1));
    let key = any_string();
    Ok(format!(r"(\{{({key}:{inner}(,{key}:{inner})*)?\}})"))
}

struct Writer<'a> {
    root: &'a Value,
    /// The `$ref`s being written, outermost first, so one that refers back
    /// into itself is refused.
    following: Vec<String>,
}

fn unsupported(keyword: &str, path: &str, why: &str, value: &Value) -> wisent_errors::Fault {
    refuse(&SCHEMA_UNSUPPORTED, &[("keyword", keyword), ("path", path), ("why", why), ("value", &value.to_string())])
}

fn malformed(path: &str, value: &Value, expected: &str) -> wisent_errors::Fault {
    refuse(&SCHEMA_MALFORMED, &[("path", path), ("value", &value.to_string()), ("expected", expected)])
}

/// `schema` written as a pattern of the compact JSON answers it admits.
pub fn pattern_of(schema: &Value) -> Result<String> {
    Writer { root: schema, following: Vec::new() }.write(schema, "#")
}

/// The length repeat `{min,max}` of `minimum`/`maximum` named `low` and
/// `high` in `fields`, read as whole numbers.
fn bounds(fields: &Map<String, Value>, low: &str, high: &str, path: &str) -> Result<(usize, Option<usize>)> {
    let read = |name: &str| -> Result<Option<usize>> {
        match fields.get(name) {
            None => Ok(None),
            Some(value) => value
                .as_u64()
                .map(|number| Some(number as usize))
                .ok_or_else(|| malformed(&format!("{path}/{name}"), value, "a whole number of at least zero")),
        }
    };
    // fallback: no lower bound is zero, the least any length or count is.
    let min = read(low)?.unwrap_or(0);
    let max = read(high)?;
    if max.is_some_and(|max| max < min) {
        return Err(malformed(&format!("{path}/{high}"), &fields[high], &format!("at least {low}, {min}")));
    }
    Ok((min, max))
}

/// The repeat `{min,max}` written for a pattern.
fn repeat(min: usize, max: Option<usize>) -> String {
    match max {
        Some(max) => format!("{{{min},{max}}}"),
        None => format!("{{{min},}}"),
    }
}

impl Writer<'_> {
    fn write(&mut self, schema: &Value, path: &str) -> Result<String> {
        let fields = match schema {
            Value::Bool(true) => return Ok(any(declared_depth("true", path, schema)?)),
            Value::Bool(false) => return Err(unsupported("false", path, "admits no value, so no answer could be written", schema)),
            Value::Object(fields) => fields,
            other => return Err(malformed(path, other, "an object or a boolean")),
        };
        if let Some(keyword) = fields
            .keys()
            .find(|keyword| !ANNOTATIONS.contains(&keyword.as_str()) && !ENFORCED.contains(&keyword.as_str()))
        {
            return Err(unsupported(
                keyword,
                path,
                "states a condition no automaton over characters checks, and leaving it unchecked would answer something the schema refuses",
                &fields[keyword],
            ));
        }
        if let Some(target) = fields.get("$ref") {
            if fields.len() > 1 && fields.keys().any(|keyword| keyword != "$ref" && !ANNOTATIONS.contains(&keyword.as_str())) {
                return Err(unsupported("$ref", path, "stands beside other constraints, which would each have to hold too", target));
            }
            return self.reference(target, path);
        }
        if let Some(value) = fields.get("const") {
            return Ok(format!("({})", literal(&value.to_string())));
        }
        if let Some(values) = fields.get("enum") {
            let listed = values.as_array().filter(|values| !values.is_empty()).ok_or_else(|| malformed(&format!("{path}/enum"), values, "a list of at least one value"))?;
            let options: Vec<String> = listed.iter().map(|value| literal(&value.to_string())).collect();
            return Ok(format!("({})", options.join("|")));
        }
        for keyword in ["anyOf", "oneOf"] {
            if let Some(options) = fields.get(keyword) {
                let listed = options.as_array().filter(|options| !options.is_empty()).ok_or_else(|| malformed(&format!("{path}/{keyword}"), options, "a list of at least one schema"))?;
                let mut written = Vec::with_capacity(listed.len());
                for (index, option) in listed.iter().enumerate() {
                    written.push(self.write(option, &format!("{path}/{keyword}/{index}"))?);
                }
                return Ok(format!("({})", written.join("|")));
            }
        }
        let types: Vec<&str> = match fields.get("type") {
            None if fields.contains_key("properties") => vec!["object"],
            None if fields.contains_key("items") => vec!["array"],
            None => return Ok(any(declared_depth("type", path, schema)?)),
            Some(Value::String(name)) => vec![name.as_str()],
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| name.as_str().ok_or_else(|| malformed(&format!("{path}/type"), &fields["type"], "a type name or a list of them")))
                .collect::<Result<_>>()?,
            Some(other) => return Err(malformed(&format!("{path}/type"), other, "a type name or a list of them")),
        };
        let mut written = Vec::with_capacity(types.len());
        for name in types {
            written.push(self.typed(name, fields, path)?);
        }
        Ok(format!("({})", written.join("|")))
    }

    /// The schema `target` names, written in place.
    fn reference(&mut self, target: &Value, path: &str) -> Result<String> {
        let name = target.as_str().ok_or_else(|| malformed(&format!("{path}/$ref"), target, "a reference such as #/$defs/name"))?;
        if self.following.iter().any(|followed| followed == name) {
            return Err(unsupported("$ref", path, "refers back into itself, a recursion no automaton over characters bounds", target));
        }
        let resolved = if name == "#" {
            self.root
        } else {
            let pointer = name.strip_prefix('#').ok_or_else(|| unsupported("$ref", path, "points outside this schema, and nothing is fetched", target))?;
            let mut at = self.root;
            for part in pointer.split('/').skip(1) {
                let part = part.replace("~1", "/").replace("~0", "~");
                at = at.get(part.as_str()).ok_or_else(|| malformed(&format!("{path}/$ref"), target, "a reference to a schema this one holds"))?;
            }
            at
        };
        self.following.push(name.to_owned());
        let written = self.write(resolved, name);
        self.following.pop();
        written
    }
}

mod types;
