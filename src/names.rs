//! The product's names, as `stado product name sync` renders them from
//! wisent-names.json into src/names.rs. Edit the template beside it; sync
//! writes names.rs again after every rename.
//!
//! Each name is written once, in its macro; the constant of the same field
//! reads the macro. Text built at run time reads the constants (`format!`);
//! a `static` or `const` the compiler joins from literals reads the macros
//! (`concat!(crate::own_program!(), " errors show")`), so a declared cause,
//! an entry or a documentation link stays a `&'static str`. The binary reads
//! them through the library (`ster::own_program!()`, `ster::names::PROGRAM`).

/// The product's id in the catalog (`own.id`), as Stado's consumer name and
/// the per-user directories write it.
pub const ID: &str = crate::own_id!();
/// The product's display name (`own.name`), as prose writes it.
pub const NAME: &str = crate::own_name!();
/// The program's name (`own.program`), as every command line writes it.
pub const PROGRAM: &str = crate::own_program!();
/// The prefix of every environment variable the product reads
/// (`own.environment_prefix`).
pub const ENVIRONMENT_PREFIX: &str = crate::own_environment_prefix!();

/// [`ID`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_id {
    () => {
        "ster"
    };
}

/// [`NAME`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_name {
    () => {
        "Ster"
    };
}

/// [`PROGRAM`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_program {
    () => {
        "ster"
    };
}

/// [`ENVIRONMENT_PREFIX`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_environment_prefix {
    () => {
        "STER_"
    };
}

/// The product's GitHub repository, `owner/name` (`own.owner_repository`),
/// for `concat!`.
#[macro_export]
macro_rules! own_owner_repository {
    () => {
        "wisent-ai/ster"
    };
}
