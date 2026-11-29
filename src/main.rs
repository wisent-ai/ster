//! The `ster` binary. Everything it owns lives in `cli` and in `request`, the
//! desktop's request protocol, which decodes a tuning request straight into the
//! CLI's own command; the work itself is the library's.

mod cli;
mod request;

use std::process::ExitCode;

/// Runs the command and exits with the status its failure declares: 2 for a
/// usage refusal, 69 when retrying unchanged can help, 1 for every other
/// failure (`ster::failures`). The refusal is printed as `Error: ` and the
/// chain, as before any cause was declared. Once the status is known, the run
/// is queued for telemetry as the user agreed (`ster telemetry`), which never
/// changes the output or the status.
fn main() -> ExitCode {
    // Said once a day, on stderr and only to a terminal: what Ster runs
    // without on this machine and the command that installs it.
    stado_notice::announce(ster::names::ID, "cli");
    // A `?` on a Candle result no site declared is declared here by its
    // variant, so every command ends in a declared refusal naming it.
    let result = cli::run().map_err(|error| ster::failures::tensor::settle(error, &cli::shown()));
    let status = match &result {
        Ok(()) => ster::failures::SUCCESS_EXIT,
        Err(error) => {
            eprintln!("Error: {error:?}");
            ster::failures::exit_code(error)
        }
    };
    cli::finish(result.as_ref().err(), status);
    if status == ster::failures::SUCCESS_EXIT {
        return ExitCode::SUCCESS;
    }
    match u8::try_from(status) {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!(
                "{}: the exit status {status} of this failure does not fit a process exit status ({error}); {} exits 1",
                ster::names::PROGRAM,
                ster::names::PROGRAM
            );
            ExitCode::FAILURE
        }
    }
}
