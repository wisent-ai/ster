//! The canonical JSON a receipt's hash is taken over, the same text
//! compliance-cli's verifier writes for the same receipt: object keys sorted
//! by their bytes at every depth, `,` and `:` with no whitespace, strings
//! and numbers as serde_json writes them (non-ASCII unescaped, an f64 in
//! its shortest round-tripping form). The order is sorted here rather than
//! left to `serde_json::Map`, whose order a dependency enabling
//! `preserve_order` would change.

use dane::Value;

use super::digest::bytes_sha256;

/// The two fields a receipt's hash leaves out: the hash itself, and the
/// signature made over it, as compliance-cli's verifier leaves them out:
/// <https://github.com/wisent-ai/compliance-cli/blob/main/src/ai/receipt/mod.rs>
const UNHASHED: [&str; 2] = ["receipt_sha256", "signature"];

/// `value` as canonical JSON text.
pub fn canonical(value: &Value) -> String {
    let mut text = String::new();
    write(value, &mut text);
    text
}

fn write(value: &Value, text: &mut String) {
    match value {
        Value::Object(fields) => {
            let mut keys: Vec<&String> = fields.keys().collect();
            keys.sort();
            text.push('{');
            for (index, key) in keys.into_iter().enumerate() {
                if index > 0 {
                    text.push(',');
                }
                text.push_str(&crate::json::compact(key));
                text.push(':');
                write(&fields[key], text);
            }
            text.push('}');
        }
        Value::Array(items) => {
            text.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    text.push(',');
                }
                write(item, text);
            }
            text.push(']');
        }
        scalar => text.push_str(&crate::json::compact(scalar)),
    }
}

/// The `receipt_sha256` of `receipt` as written: the SHA-256 of its
/// canonical JSON without `receipt_sha256` and `signature`. The numbers
/// are the ones the document holds, so a reader hashes what it read.
pub fn receipt_sha256(receipt: &Value) -> String {
    let mut hashed = receipt.clone();
    if let Value::Object(fields) = &mut hashed {
        for field in UNHASHED {
            fields.remove(field);
        }
    }
    bytes_sha256(canonical(&hashed).as_bytes())
}
