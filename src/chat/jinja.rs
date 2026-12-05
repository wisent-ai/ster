//! What Hugging Face's renderer adds on top of stock Jinja2: the two globals
//! chat templates call (`raise_exception`, `strftime_now`) and its `tojson`.
//! Python's string and mapping methods are the engine's own
//! (`tekst::jinja`); anything outside them is an error from the
//! engine, naming the template's own line.

use std::time::{SystemTime, UNIX_EPOCH};

use tekst::jinja::{Error, ErrorKind, Value};

pub(crate) mod calendar;
pub(crate) mod json;
use calendar::{civil_from_days, days_from_civil};

/// The source with Transformers' `{% generation %}` … `{% endgeneration %}`
/// blocks, which mark the assistant's tokens for `return_assistant_tokens_mask`
/// and otherwise render their body unchanged (Transformers'
/// `AssistantTracker` extension), written as an always-true `if` so stock
/// Jinja renders them the same, whitespace control included.
pub(super) fn plain_generation_blocks(source: String) -> String {
    let opening =
        tekst::Regex::new(r"\{%(-?)\s*generation\s*(-?)%\}").expect("a fixed pattern compiles");
    let closing =
        tekst::Regex::new(r"\{%(-?)\s*endgeneration\s*(-?)%\}").expect("a fixed pattern compiles");
    let source = opening.replace_all(&source, "{%${1} if true ${2}%}");
    closing
        .replace_all(&source, "{%${1} endif ${2}%}")
        .into_owned()
}

/// Hugging Face's own template globals, which stock Jinja does not have.
///
/// Templates call `raise_exception` to reject a conversation they cannot
/// represent — alternating-role checks, mostly — and the message is the
/// template author's, so it travels out unchanged.
pub(super) fn raise_exception(positional: &[Value], _keywords: &[(String, Value)]) -> Result<Value, Error> {
    // fallback: a call without a message raises with none.
    let message = positional.first().map(Value::to_string).unwrap_or_default();
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// `strftime_now(format)`, as the Llama 3.2 family's template calls it to
/// stamp today's date into the system prompt.
///
/// UTC, and only the directives a chat template plausibly uses. An unknown
/// directive is an error rather than a passthrough: a template asking for a
/// field this cannot produce would otherwise render a literal `%V` into the
/// model's context.
pub(super) fn strftime_now(positional: &[Value], _keywords: &[(String, Value)]) -> Result<Value, Error> {
    let Some(format) = positional.first().and_then(Value::as_str) else {
        return Err(Error::new(ErrorKind::InvalidOperation, "strftime_now takes a format string"));
    };
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        // discarded: the clock's error says only how far before 1970 it is, and the sentence says it is before 1970.
        .map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                "the system clock is before 1970",
            )
        })?
        .as_secs() as i64;
    let days = seconds.div_euclid(86_400); /* https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_19 */
    let time = seconds.rem_euclid(86_400); /* https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_19 */
    let (year, month, day) = civil_from_days(days);
    let (hour, minute, second) = (time / 3600, (time % 3600) / 60, time % 60); /* https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap04.html#tag_04_19 */
    let weekday = (days + 4).rem_euclid(7) as usize; /* https://howardhinnant.github.io/date_algorithms.html */
    let year_day = days - days_from_civil(year, 1, 1) + 1; /* https://pubs.opengroup.org/onlinepubs/9799919799/functions/strftime.html */
    const MONTHS: &[&str] = &[
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: &[&str] = &[
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let mut out = String::with_capacity(format.len());
    let mut chars = format.chars();
    while let Some(character) = chars.next() {
        if character != '%' {
            out.push(character);
            continue;
        }
        // `%-d` is glibc's "no leading zero"; templates that format a date the
        // way a human writes it use it, so it is understood rather than
        // rejected.
        let (pad, directive) = match chars.next() {
            Some('-') => (false, chars.next()),
            other => (true, other),
        };
        let Some(directive) = directive else {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "strftime format ends in a bare %",
            ));
        };
        match directive {
            '%' => out.push('%'),
            'Y' => out.push_str(&year.to_string()),
            'y' => out.push_str(&two(year.rem_euclid(100) as i64, pad)), /* https://pubs.opengroup.org/onlinepubs/9799919799/functions/strftime.html */
            'm' => out.push_str(&two(month as i64, pad)),
            'd' | 'e' => out.push_str(&two(day as i64, pad)),
            'H' => out.push_str(&two(hour, pad)),
            'M' => out.push_str(&two(minute, pad)),
            'S' => out.push_str(&two(second, pad)),
            'b' | 'h' => out.push_str(&MONTHS[month as usize - 1][..3]), /* https://pubs.opengroup.org/onlinepubs/9799919799/functions/strftime.html */
            'B' => out.push_str(MONTHS[month as usize - 1]),
            'a' => out.push_str(&DAYS[weekday][..3]), /* https://pubs.opengroup.org/onlinepubs/9799919799/functions/strftime.html */
            'A' => out.push_str(DAYS[weekday]),
            'j' => out.push_str(&format!("{year_day:03}")),
            other => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("strftime directive %{other} is not supported"),
                ));
            }
        }
    }
    Ok(Value::from(out))
}

fn two(value: i64, pad: bool) -> String {
    if pad {
        format!("{value:02}")
    } else {
        value.to_string()
    }
}
