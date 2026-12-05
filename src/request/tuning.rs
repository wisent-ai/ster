//! Decode the actual CLI enum directly, without rebuilding argv: the
//! operation's word names the variant and the body holds its fields.

use dane::FromData;

use super::requests::Validate;
use crate::cli::{input::InputCheck, tune::TuneCommand};

pub(super) fn decode(word: &str, body: &[u8]) -> Result<TuneCommand, dane::Error> {
    let content: dane::Value = dane::from_slice(body)?;
    let mut operation = dane::Map::new();
    operation.push(word.to_owned(), content);
    TuneCommand::from_data(&dane::Value::Object(operation))
}

impl Validate for TuneCommand {
    fn validate(&self) -> wisent_errors::Fallible<()> {
        self.check()
    }
}
