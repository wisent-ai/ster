//! How Ster's steering workflows fail (src/workflow, src/representation/mod.rs):
//! choosing the layers a run reads, reading a prompt set, fitting and
//! scoring a direction, holding pairs out to rank on, comparing artifacts,
//! projecting and scoring along a direction, exporting representations and
//! measuring parity with a reference implementation.

use wisent_errors::Operation;

#[path = "artifacts/combine.rs"]
pub mod combine;
#[path = "artifacts/compare.rs"]
pub mod compare;
#[path = "layers_kept/direction.rs"]
pub mod direction;
#[path = "layers_kept/holdout.rs"]
pub mod holdout;
#[path = "artifacts/interop.rs"]
pub mod interop;
#[path = "fitting/iti.rs"]
pub mod iti;
#[path = "layers_kept/layers.rs"]
pub mod layers;
pub mod parity;
#[path = "artifacts/project.rs"]
pub mod project;
pub mod prompts;
#[path = "fitting/sae.rs"]
pub mod sae;
pub mod sweep;

/// docs/guide/errors/workflow.md, where these functionalities are listed.
const DOCS: &str = page!("workflow");

pub(super) static OPERATIONS: &[&Operation] = &[
    &layers::LAYERS,
    &prompts::PROMPTS,
    &direction::DIRECTION,
    &holdout::HOLDOUT,
    &holdout::TRAIN,
    &holdout::OPTIMIZE,
    &holdout::CURVE,
    &holdout::EVALUATE,
    &compare::COMPARE,
    &project::PROJECT,
    &project::SCORE,
    &prompts::EXTRACT,
    &parity::PARITY,
    &iti::ITI,
    &sae::SAE,
    &interop::INTEROP,
    &sweep::SWEEP,
    &combine::COMBINE,
];
