//! The bearer that guards `/v1/ster/weights`: a server started without
//! `--weights-token-env` refuses every weights request, and one started
//! with it lets through only a request whose `Authorization` header holds
//! the bearer that variable held.

use crate::failures::{
    refuse,
    runtime::serve::{WEIGHTS_UNAUTHORIZED, WEIGHTS_UNGUARDED},
};

use super::super::Guard;
use super::super::http::Answer;

/// The scheme an `Authorization` header names a bearer token with
/// (RFC 6750, section 2.1: https://www.rfc-editor.org/rfc/rfc6750#section-2.1).
const BEARER: &str = "Bearer ";

/// Whether `authorization`, the request's `Authorization` header, holds
/// `guard`'s bearer; refused with 403 when no bearer is declared and 401
/// when the header does not hold it. The header's value is never echoed.
pub(in crate::serve) fn authorized(guard: Option<&Guard>, authorization: Option<&str>) -> Result<(), Answer> {
    let Some(guard) = guard else {
        return Err(Answer::refused(refuse(&WEIGHTS_UNGUARDED, &[]), Answer::FORBIDDEN));
    };
    let state = match authorization {
        None => "header is absent",
        Some(value) => match scheme_stripped(value) {
            None => "header names no Bearer credential",
            Some(token) if same(token.as_bytes(), guard.bearer.as_bytes()) => return Ok(()),
            Some(_) => "header holds another bearer",
        },
    };
    Err(Answer::refused(
        refuse(&WEIGHTS_UNAUTHORIZED, &[("state", state), ("variable", &guard.variable)]),
        Answer::UNAUTHORIZED,
    ))
}

/// The credential after a `Bearer` scheme, whose name is matched without
/// regard to case (RFC 9110, section 11.1:
/// https://www.rfc-editor.org/rfc/rfc9110#section-11.1).
fn scheme_stripped(value: &str) -> Option<&str> {
    let scheme = value.get(..BEARER.len())?;
    scheme.eq_ignore_ascii_case(BEARER).then(|| value[BEARER.len()..].trim())
}

/// Whether two byte strings are equal, every byte of the shorter compared
/// whatever the first difference, so the time an answer takes tells a
/// guesser nothing of how much of the bearer it had right.
fn same(left: &[u8], right: &[u8]) -> bool {
    let differing = left.iter().zip(right).fold(u8::default(), |differing, (left, right)| differing | (left ^ right));
    left.len() == right.len() && differing == u8::default()
}
