//! Writing Ster's own values as JSON: reports, artifacts, sidecars, states.
//!
//! serde_json refuses to write a value for two reasons only: a map key that
//! is not a string, number or boolean (`serde_json::ser::MapKeySerializer`),
//! and a hand-written `impl Serialize` that returns `Error::custom`. Every
//! type src/ writes derives `Serialize` over strings, numbers, booleans,
//! options, vectors, `serde_json::Value` and maps keyed by `String`, `&str`
//! or `usize`, and src/ holds no `impl Serialize` of its own. So no input,
//! checkpoint, config or request can make writing one fail; a type that broke
//! this would fail every run that writes it, which its first test shows.

use dane::ToData;
use dane::Value;

/// What every expect below rests on, quoted from the module comment.
const PLAIN: &str = "src/ holds no `impl Serialize` and no map keyed by anything but a string or an integer";

/// `value` as a JSON value.
pub fn value<T: ToData + ?Sized>(value: &T) -> Value {
    dane::to_value(value).expect(PLAIN)
}

/// `value` as indented JSON text.
pub fn pretty<T: ToData + ?Sized>(value: &T) -> String {
    dane::to_string_pretty(value).expect(PLAIN)
}

/// `value` as JSON text on one line.
pub fn compact<T: ToData + ?Sized>(value: &T) -> String {
    dane::to_string(value).expect(PLAIN)
}
