//! How reading a PEFT LoRA adapter into a Ster adapter fails
//! (src/tune/artifact/import.rs): a base Ster cannot name modules of, a
//! configuration a Ster adapter cannot carry, a tensor that adapts no
//! projection of the model, and pairs that do not cover every layer and
//! target alike.

use wisent_errors::{Cause, Code, Operation};

use super::super::file::FILE;
use super::super::lora::artifact::ARTIFACT;
use super::DOCS;
use super::rewrite::FIT;

/// What every cause of an import says failed.
const FAILED: &str = "importing the PEFT adapter at {path}";

pub static GGUF_UNIMPORTABLE: Cause = Cause {
    id: "gguf-unimportable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: "{model} is a GGUF checkpoint, and a PEFT adapter names the modules of the base model's safetensors release, which a GGUF file's tensor names are not",
    observed: "{model}: a .gguf file",
    remedy: concat!("import against the base model's safetensors release (`", crate::own_program!(), " tune import --model <release> --peft {path} --output <adapter>`)"),
    test: "tests/tuning/export/import.sh::a_gguf_base_is_refused",
};

pub static CONFIG_FIELD: Cause = Cause {
    id: "config-field",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: "its adapter_config.json {state} {field}, which says {meaning}",
    observed: "{field}: {value}",
    remedy: "import an adapter_config.json PEFT wrote, unedited",
    test: "tests/tuning/export/import.sh::a_config_without_its_rank_is_refused",
};

pub static PEFT_UNSUPPORTED: Cause = Cause {
    id: "peft-unsupported",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: concat!("its adapter_config.json states {field} {value}, and a ", crate::own_name!(), " adapter {why}"),
    observed: "{field}: {value}",
    remedy: "import a LoRA adapter trained without it, or merge this one into its base with peft and load the merged checkpoint",
    test: "tests/tuning/export/import.sh::a_setting_a_ster_adapter_cannot_carry_is_refused",
};

pub static WEIGHTS_UNPLACED: Cause = Cause {
    id: "weights-unplaced",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: "its weights hold {name}, which adapts no projection of {model} a LoRA pair can sit on",
    observed: "{name}; {count} adapter tensors in all",
    remedy: "import against the base model the adapter was trained for (its adapter_config.json names it as base_model_name_or_path)",
    test: "tests/tuning/export/import.sh::a_tensor_of_another_model_is_refused",
};

pub static SITES_UNEVEN: Cause = Cause {
    id: "sites-uneven",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: FAILED,
    cause: concat!("it adapts {targets} at layers {layers}, but {target} of layer {layer} carries no pair, and a ", crate::own_name!(), " adapter holds one on every target of every layer it names"),
    observed: "{sites} adapted projections of the {expected} its targets and layers span",
    remedy: "import an adapter trained on the same targets at every layer it adapts",
    test: "tests/tuning/export/import.sh::pairs_missing_from_a_layer_are_refused",
};

/// `ster tune import`: a PEFT LoRA adapter read into a Ster adapter.
pub static IMPORT: Operation = Operation {
    id: "ster.tune.import",
    entries: &[concat!(crate::own_program!(), " tune import"), concat!(crate::own_program!(), " request tune/import")],
    uses: &[&FILE, &FIT, &ARTIFACT],
    summary: "read a PEFT LoRA adapter directory (adapter_config.json and adapter_model.safetensors, rsLoRA and DoRA included) and write it as the Ster adapter of the base it adapts, its pairs named after the projections they sit on",
    docs: DOCS,
    warnings: &[],
    causes: &[&GGUF_UNIMPORTABLE, &CONFIG_FIELD, &PEFT_UNSUPPORTED, &WEIGHTS_UNPLACED, &SITES_UNEVEN],
};
