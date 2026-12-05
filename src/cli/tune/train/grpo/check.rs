//! What `ster request tune/grpo` refuses of its fields before the run's own
//! checks, which the command line already refuses through clap.

use super::GrpoArgs;
use crate::cli::input::{self, InputCheck};

impl InputCheck for GrpoArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.model.check()?;
        input::required_path(&self.prompts, "tune/grpo prompts")?;
        input::required_path(&self.output, "tune/grpo output")?;
        if let Some(model) = &self.user_model {
            input::required_text(model, "tune/grpo userModel")?;
        }
        if let Some(revision) = &self.user_revision {
            input::required_text(revision, "tune/grpo userRevision")?;
            if self.user_model.is_none() {
                return Err(ster::failures::request::unpaired(
                    "tune/grpo",
                    "userRevision",
                    revision,
                    "userModel",
                ));
            }
        }
        if let Some(environment) = &self.environment {
            input::required_text(environment, "tune/grpo environment")?;
        }
        self.objective.check()?;
        self.servers.check()?;
        self.memory.check()?;
        self.durable.check()
    }
}
