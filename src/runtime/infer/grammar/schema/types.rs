//! The values one JSON type admits, written as a pattern: strings, numbers,
//! arrays and objects with exactly their properties.

use super::*;

impl Writer<'_> {
    /// The values of type `name` the schema's `fields` admit.
    pub(super) fn typed(&mut self, name: &str, fields: &Map<String, Value>, path: &str) -> Result<String> {
        Ok(match name {
            "string" => match fields.get("pattern") {
                Some(pattern) => {
                    if fields.contains_key("minLength") || fields.contains_key("maxLength") {
                        return Err(unsupported("minLength", path, "stands beside pattern, and a length of a pattern's matches is not written into it", pattern));
                    }
                    let pattern = pattern.as_str().ok_or_else(|| malformed(&format!("{path}/pattern"), pattern, "a pattern as text"))?;
                    // fallback: a pattern with no anchors is taken whole, as JSON Schema matches one anywhere
                    let pattern = pattern.strip_prefix('^').unwrap_or(pattern);
                    let pattern = pattern.strip_suffix('$').unwrap_or(pattern);
                    format!("(\"({pattern})\")")
                }
                None => {
                    let (min, max) = bounds(fields, "minLength", "maxLength", path)?;
                    format!("(\"{STRING_CHARACTER}{}\")", repeat(min, max))
                }
            },
            "number" => NUMBER.to_owned(),
            "integer" => INTEGER.to_owned(),
            "boolean" => "(true|false)".to_owned(),
            "null" => "null".to_owned(),
            "array" => {
                let item = match fields.get("items") {
                    None => any(declared_depth("items", path, &Value::Object(fields.clone()))?.saturating_sub(1)),
                    Some(items) => self.write(items, &format!("{path}/items"))?,
                };
                let (min, max) = bounds(fields, "minItems", "maxItems", path)?;
                let rest = |min: usize, max: Option<usize>| repeat(min, max);
                match (min, max) {
                    (_, Some(0)) => r"\[\]".to_owned(),
                    (0, max) => format!(r"\[({item}(,{item}){})?\]", rest(0, max.map(|max| max - 1))),
                    (min, max) => format!(r"\[{item}(,{item}){}\]", rest(min - 1, max.map(|max| max - 1))),
                }
            }
            "object" => self.object(fields, path)?,
            other => return Err(malformed(&format!("{path}/type"), &Value::String(other.to_owned()), "one of string, number, integer, boolean, null, array, object")),
        })
    }

    /// The objects the schema's `fields` admit: exactly its properties, the
    /// required ones always, the others where they stand or not at all.
    fn object(&mut self, fields: &Map<String, Value>, path: &str) -> Result<String> {
        let Some(properties) = fields.get("properties") else {
            return any_object("properties", path, &Value::Object(fields.clone()));
        };
        let properties = properties.as_object().ok_or_else(|| malformed(&format!("{path}/properties"), properties, "an object of schemas"))?;
        match fields.get("additionalProperties") {
            None | Some(Value::Bool(false)) => {}
            Some(other) => return Err(unsupported("additionalProperties", path, "admits properties the schema does not name, and an object written beside its properties has no single pattern", other)),
        }
        let required: Vec<&str> = match fields.get("required") {
            None => Vec::new(),
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| name.as_str().ok_or_else(|| malformed(&format!("{path}/required"), &fields["required"], "a list of property names")))
                .collect::<Result<_>>()?,
            Some(other) => return Err(malformed(&format!("{path}/required"), other, "a list of property names")),
        };
        if let Some(name) = required.iter().find(|name| !properties.contains_key(**name)) {
            return Err(unsupported("required", path, &format!("names {name}, which properties does not describe"), &fields["required"]));
        }
        let mut members = Vec::with_capacity(properties.len());
        for (name, schema) in properties {
            let key = literal(&Value::String(name.clone()).to_string());
            let value = self.write(schema, &format!("{path}/properties/{name}"))?;
            members.push((format!("{key}:{value}"), required.contains(&name.as_str())));
        }
        if members.is_empty() {
            return Ok(r"\{\}".to_owned());
        }
        // Every way the members can stand: the first one present is any
        // optional one before the first required one, or that one; after
        // it each required member follows with a comma, each optional one
        // with a comma or not at all.
        let mut alternatives = Vec::new();
        for (first, (member, needed)) in members.iter().enumerate() {
            let mut text = member.clone();
            for (later, later_needed) in &members[first + 1..] {
                if *later_needed {
                    text.push_str(&format!(",{later}"));
                } else {
                    text.push_str(&format!("(,{later})?"));
                }
            }
            alternatives.push(text);
            if *needed {
                break;
            }
        }
        let body = alternatives.join("|");
        Ok(if members.iter().any(|(_, needed)| *needed) {
            format!(r"(\{{({body})\}})")
        } else {
            format!(r"(\{{({body})?\}})")
        })
    }
}
