//! The names this product's tests use, as `stado product name sync`
//! renders them from wisent-names.json into tests/support/names.rs. Edit the
//! template beside it; sync writes names.rs again after every rename.
//!
//! A test names its product, its program, its environment prefix, its state
//! directory, its binary and the authority it reaches only from here: the
//! root of each test target includes this file once (`#[path = …] mod
//! names;`), tests read `crate::names::PROGRAM` and its kind at run time,
//! `crate::own_program!()` and its kind where the compiler joins literals
//! (`concat!`), and `crate::own_bin!()` for the program's path. No test
//! writes a product's name, names the product's own crate or hands the
//! compiler a name (`env!("CARGO_BIN_EXE_<program>")`).
#![allow(dead_code, unused_imports, unused_macros)]

/// The product's own library, for a test that reads its declarations
/// (`crate::names::product::…`): named here once, so no test file
/// writes the crate's name.
pub use ::ster as product;

/// The product's id in the catalog (`own.id`).
pub const ID: &str = crate::own_id!();
/// The product's display name (`own.name`), as prose writes it.
pub const NAME: &str = crate::own_name!();
/// The program's name (`own.program`), as every command line writes it.
pub const PROGRAM: &str = crate::own_program!();
/// The directory under the home holding the product's state (`own.state_directory`).
pub const STATE_DIRECTORY: &str = crate::own_state_directory!();
/// The prefix of every environment variable the product reads (`own.environment_prefix`).
pub const ENVIRONMENT_PREFIX: &str = crate::own_environment_prefix!();
/// The product's site (`own.site`), with its scheme and no trailing slash.
pub const SITE: &str = crate::own_site!();
/// The product's site without its scheme (`own.address`).
pub const ADDRESS: &str = crate::own_address!();
/// The label of the product's service unit (`own.unit_label`).
pub const UNIT_LABEL: &str = crate::own_unit_label!();
/// The product's GitHub repository, `owner/name` (`own.owner_repository`).
pub const OWNER_REPOSITORY: &str = crate::own_owner_repository!();
/// The authority's id in the catalog (`authority.id`).
pub const AUTHORITY_ID: &str = crate::authority_id!();
/// The authority's display name (`authority.name`).
pub const AUTHORITY_NAME: &str = crate::authority_name!();
/// The authority's program (`authority.program`).
pub const AUTHORITY_PROGRAM: &str = crate::authority_program!();
/// The prefix of the authority's environment variables (`authority.environment_prefix`).
pub const AUTHORITY_ENVIRONMENT_PREFIX: &str = crate::authority_environment_prefix!();
/// The authority's state directory under the home (`authority.state_directory`).
pub const AUTHORITY_STATE_DIRECTORY: &str = crate::authority_state_directory!();

/// The full name of the product's environment variable `suffix` names.
pub fn variable(suffix: &str) -> String {
    format!("{ENVIRONMENT_PREFIX}{suffix}")
}

/// The full name of the authority's environment variable `suffix` names.
pub fn authority_variable(suffix: &str) -> String {
    format!("{AUTHORITY_ENVIRONMENT_PREFIX}{suffix}")
}

/// [`ID`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_id { () => { "ster" }; }

/// [`NAME`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_name { () => { "Ster" }; }

/// [`PROGRAM`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_program { () => { "ster" }; }

/// [`STATE_DIRECTORY`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_state_directory { () => { ".ster" }; }

/// [`ENVIRONMENT_PREFIX`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_environment_prefix { () => { "STER_" }; }

/// The product's environment variable `suffix` names, as a literal.
#[macro_export]
macro_rules! own_variable { ($suffix:literal) => { concat!("STER_", $suffix) }; }

/// [`SITE`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_site { () => { "https://ster.wisent.com" }; }

/// [`ADDRESS`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_address { () => { "ster.wisent.com" }; }

/// [`UNIT_LABEL`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_unit_label { () => { "com.wisent.ster" }; }

/// [`OWNER_REPOSITORY`] as a literal, for `concat!`.
#[macro_export]
macro_rules! own_owner_repository { () => { "wisent-ai/ster" }; }

/// The built program's path, for `Command::new`.
#[macro_export]
macro_rules! own_bin { () => { env!("CARGO_BIN_EXE_ster") }; }

/// [`AUTHORITY_ID`] as a literal, for `concat!`.
#[macro_export]
macro_rules! authority_id { () => { "stado" }; }

/// [`AUTHORITY_NAME`] as a literal, for `concat!`.
#[macro_export]
macro_rules! authority_name { () => { "Stado" }; }

/// [`AUTHORITY_PROGRAM`] as a literal, for `concat!`.
#[macro_export]
macro_rules! authority_program { () => { "stado" }; }

/// [`AUTHORITY_ENVIRONMENT_PREFIX`] as a literal, for `concat!`.
#[macro_export]
macro_rules! authority_environment_prefix { () => { "STADO_" }; }

/// [`AUTHORITY_STATE_DIRECTORY`] as a literal, for `concat!`.
#[macro_export]
macro_rules! authority_state_directory { () => { ".stado" }; }
