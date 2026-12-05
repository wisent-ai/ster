//! How a steering artifact fails to cross into or out of llama.cpp's control
//! vector format (src/workflow/interop.rs): a file that is no control
//! vector, a direction of another width, and one at a layer the model lacks.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;
use super::direction::DIRECTION;

pub static CONTROL_UNREADABLE: Cause = Cause {
    id: "control-unreadable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the control vector {path}",
    cause: "{path} is not a llama.cpp control vector: {error}",
    observed: "{path}: {error}",
    remedy: "name a GGUF file whose general.architecture is controlvector, as repeng's export_gguf and llama.cpp's cvector-generator write",
    test: "tests/steering/interop.sh::a_file_that_is_no_control_vector_is_refused",
};

pub static CONTROL_WIDTH: Cause = Cause {
    id: "control-width",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the control vector {path} for {model}",
    cause: "its {tensor} holds {found} values, and {model}'s residual stream is {hidden} wide",
    observed: "{tensor}: {found} values; hidden_size {hidden}",
    remedy: "import the control vector against the model it was made for",
    test: "tests/steering/interop.sh::a_control_vector_of_another_width_is_refused",
};

pub static CONTROL_LAYER: Cause = Cause {
    id: "control-layer",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "reading the control vector {path} for {model}",
    cause: "its {tensor} is added after layer {index} as llama.cpp counts them from 1, and {model}'s layers are 1 to {count} that way",
    observed: "{tensor}; {count} layers",
    remedy: "import the control vector against the model it was made for",
    test: "tests/steering/interop.sh::a_control_vector_past_the_model_is_refused",
};

/// `ster vector export --format gguf` and `ster vector import --format gguf`.
pub static INTEROP: Operation = Operation {
    id: "ster.vector.interop",
    entries: &[
        concat!(crate::own_program!(), " vector export"),
        concat!(crate::own_program!(), " vector import"),
    ],
    uses: &[&DIRECTION],
    summary: "write a steering artifact as a llama.cpp control vector (direction.N tensors in a GGUF file, N counted from 1) and read one back as a steering artifact of the model it is imported for",
    docs: DOCS,
    warnings: &[],
    causes: &[&CONTROL_UNREADABLE, &CONTROL_WIDTH, &CONTROL_LAYER],
};
