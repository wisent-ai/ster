//! How the workspace document and its directory fail, and how naming a set
//! the workspace holds fails: the layers every workspace functionality uses.
//! Reading, writing and replacing the document or its directory failing is
//! the `ster.file` layer's cause.

use wisent_errors::{Cause, Code};

/// What the workspace document is, for the `ster.file` refusals that name it.
pub const FORM: &str = concat!("the record ", crate::own_name!(), " writes itself (restore it from a copy, or move it aside and import the pair sets again with `", crate::own_program!(), " workspace import`)");

pub static HOME_UNSET: Cause = Cause {
    id: "home-unset",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: concat!("locating the ", crate::own_name!(), " workspace"),
    cause: "neither XDG_DATA_HOME nor HOME is set",
    observed: "XDG_DATA_HOME is {xdg}; HOME is {home}",
    remedy: concat!("set XDG_DATA_HOME, or HOME, to the directory the workspace lives under: $XDG_DATA_HOME/", crate::own_id!(), ", else ~/.local/share/", crate::own_id!()),
    test: "tests/workspace/failures.sh::a_workspace_without_a_home_is_refused",
};

pub static SCHEMA: Cause = Cause {
    id: "workspace-schema",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: concat!("reading the ", crate::own_name!(), " workspace {path}"),
    cause: concat!("unsupported ", crate::own_name!(), " workspace schema {found}; this ", crate::own_program!(), " reads {expected}"),
    observed: "schema: {found}",
    remedy: concat!("read it with the ", crate::own_program!(), " that wrote it, or move {path} aside and import the pair sets again with `", crate::own_program!(), " workspace import`"),
    test: "tests/workspace/failures.sh::a_workspace_of_another_schema_is_refused",
};

pub static SET_UNKNOWN: Cause = Cause {
    id: "set-unknown",
    code: Code::NotFound,
    usage: false,
    exit: None,
    failed: "finding pair set {id}",
    cause: concat!("the ", crate::own_name!(), " workspace holds no pair set named {id}; it holds {held}"),
    observed: "workspace: {path}",
    remedy: concat!("name a set the workspace holds, as `", crate::own_program!(), " workspace show` prints them, or import it with `", crate::own_program!(), " workspace import`"),
    test: "tests/workspace/failures.sh::an_unknown_set_is_refused",
};
