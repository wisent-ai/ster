//! How `ster telemetry` and `ster support` fail: through the functionalities
//! of wisent-errors' telemetry and support they run, which declare and test
//! their own causes and hand each refusal back as an envelope naming its
//! cause ([`super::relay`]).

use wisent_errors::telemetry::{CONSENT, DELIVER, RECORD, REPORT, STATUS};
use wisent_errors::{Cause, Code, Operation};

/// docs/guide/errors/telemetry.md, where this functionality is listed.
const DOCS: &str = page!("telemetry");

pub static UNDECLARED: Cause = Cause {
    id: "envelope-undeclared",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "{step}",
    cause: "wisent-errors' telemetry handed back a refusal naming no cause its functionalities declare, so its id, exit status and fix are unknown here",
    observed: "failure point {point}, code {code}, cause {named}: {detail}; its fix: {remedy}",
    remedy: concat!("follow the fix it gives; build ", crate::own_name!(), " against the wisent-errors revision whose telemetry declares that cause"),
    test: "tests/telemetry/telemetry.sh::an_envelope_naming_no_declared_cause_is_refused",
};

pub static PROGRAM_UNNAMED: Cause = Cause {
    id: "program-unnamed",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: concat!("starting the detached `", crate::own_program!(), " telemetry flush` after `", crate::own_program!(), " {command}`"),
    cause: "the system does not name this program's executable, so no detached flush can be started from it: the binary was removed or replaced while it ran",
    observed: "error kind {kind}; the system answered: {error}; the events stay queued and the next run's flush sends them",
    remedy: concat!("run `", crate::own_program!(), " telemetry flush` from an installed ", crate::own_program!(), "; `", crate::own_program!(), " telemetry show` lists what waits"),
    test: "tests/telemetry/telemetry.sh::a_flush_without_its_program_is_said",
};

/// Reading and changing what this installation sends, and sending it.
pub(super) static TELEMETRY: Operation = Operation {
    id: "ster.telemetry",
    entries: &[
        concat!(crate::own_program!(), " telemetry status"),
        concat!(crate::own_program!(), " telemetry on"),
        concat!(crate::own_program!(), " telemetry off"),
        concat!(crate::own_program!(), " telemetry show"),
        concat!(crate::own_program!(), " telemetry export"),
        concat!(crate::own_program!(), " telemetry flush"),
        concat!(crate::own_program!(), " request telemetry/status"),
        concat!(crate::own_program!(), " request telemetry/set"),
        concat!(crate::own_program!(), " request telemetry/show"),
        concat!(crate::own_program!(), " request telemetry/flush"),
    ],
    uses: &[&RECORD, &CONSENT, &DELIVER],
    summary: concat!("read and change what this installation of ", crate::own_name!(), " reports to its maintainers, and send it"),
    docs: DOCS,
    warnings: &[],
    causes: &[&UNDECLARED, &PROGRAM_UNNAMED],
};

/// support.md in the error guide, where `ster support` is listed.
const SUPPORT_DOCS: &str = page!("support");

pub static SUPPORT_UNDECLARED: Cause = Cause {
    id: "envelope-undeclared",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "{step}",
    cause: "wisent-errors' support client handed back a refusal naming no cause its functionalities declare, so its id, exit status and fix are unknown here",
    observed: "failure point {point}, code {code}, cause {named}: {detail}; its fix: {remedy}",
    remedy: concat!("follow the fix it gives; build ", crate::own_name!(), " against the wisent-errors revision whose support client declares that cause"),
    test: "tests/support/support.sh::an_envelope_naming_no_declared_cause_is_refused",
};

/// Asking Ster's support for help and reading the replies.
pub(super) static SUPPORT: Operation = Operation {
    id: "ster.support",
    entries: &[
        concat!(crate::own_program!(), " support report"),
        concat!(crate::own_program!(), " support status"),
        concat!(crate::own_program!(), " request support/report"),
        concat!(crate::own_program!(), " request support/status"),
    ],
    uses: &[&REPORT, &STATUS],
    summary: concat!("file a report with ", crate::own_name!(), "'s support from this installation and read the replies"),
    docs: SUPPORT_DOCS,
    warnings: &[],
    causes: &[&SUPPORT_UNDECLARED],
};

/// Ster's own functionalities first, then every functionality of
/// wisent-errors' telemetry and support, which a catalogue lists so `ster
/// errors show ster.telemetry` and `ster errors show ster.support` reach their
/// causes and a relayed refusal finds its declaration.
pub fn operations() -> Vec<&'static Operation> {
    let mut listed = vec![&TELEMETRY, &SUPPORT];
    listed.extend(wisent_errors::telemetry::operations());
    listed
}
