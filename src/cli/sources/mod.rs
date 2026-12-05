//! `ster sources [--all] | ster sources discover <adapter> --path <file>`: the data other
//! tools keep that Ster reads, one adapter each, named for its source, under the import
//! guidelines' contract. An example set another trainer published (openai-fine-tuning,
//! sharegpt, alpaca) is read by `tune sft --examples`; preference rows
//! (hugging-face-preferences, dpo) by `pairs import --benchmark preference`, which writes a
//! pair set; and the pair set Preferences exports (preferences-comparisons: `trait_name`
//! and `pairs` of `positive` and `negative`) is already one, so `workspace import` or
//! `--pairs` reads it as it is. `discover` reads a file as that command would and says how
//! many examples or pairs it gives, or why it is not that source; nothing is written, so
//! the writing verbs are those commands. The model checkpoints `--model` loads
//! (transformers-checkpoint, gguf, hugging-face-cache) are in `models`. An adapter named by
//! the import plan's requirement number it was listed under before adapters had names is
//! refused naming its name (`RETIRED`).

mod models;
mod named;
mod sharing;

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use argumenty::{Arguments, Verbs, Choice};
use dane::{Value, json};
use ster::failures::{refuse, sources::{ADAPTER_RENAMED, ADAPTER_UNKNOWN, SHARE_UNKEPT}};

#[derive(Debug, Arguments)]
pub(super) struct SourcesArgs {
    #[arg(long, help = concat!("List every adapter (", ster::own_name!(), " reads the same files on every system)"))]
    all: bool,
    #[command(subcommand)]
    command: Option<SourcesCommand>,
}

#[derive(Debug, Verbs)]
enum SourcesCommand {
    /// How many examples or pairs a file gives as an adapter's source.
    Discover {
        adapter: String,
        /// The file to read.
        #[arg(long)]
        path: PathBuf,
    },
    /// Whether each discovery reports its adapter and counts to Wisent Integrations; alone, the question.
    Share {
        #[arg(value_parser = ["yes", "no"])]
        answer: Option<String>,
    },
}

/// What an adapter's file holds, and so the Ster command that reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// An example set, read by `tune sft --examples`.
    Examples,
    /// Preference rows of `prompt`, `chosen` and `rejected`, read by `pairs import --benchmark preference`.
    Preference,
    /// A Ster pair set (`trait_name`, `pairs` of `positive` and `negative`), read as it is.
    PairSet,
    /// A llama.cpp control vector (repeng's `export_gguf`), read by `vector import --format gguf`.
    ControlVector,
    /// A sparse autoencoder directory (SAELens, Gemma Scope), read by `vector sae feature --sae`.
    Autoencoder,
    /// A PEFT LoRA adapter directory, read by `tune import --peft`.
    Peft,
}

/// Each adapter: its id, its source and the shape of its file.
const ADAPTERS: &[(&str, &str, Shape)] = &[
    ("hugging-face-preferences", "a Hugging Face preference dataset (prompt, chosen, rejected)", Shape::Preference),
    ("openai-fine-tuning", "OpenAI's fine-tuning JSONL (messages, or prompt and completion)", Shape::Examples),
    ("sharegpt", "ShareGPT conversations", Shape::Examples),
    ("alpaca", "Alpaca (instruction, input, output)", Shape::Examples),
    ("dpo", "DPO rows (prompt, chosen, rejected), as TRL's DPO trainer reads them", Shape::Preference),
    ("repeng", "repeng control vectors written as llama.cpp's GGUF control vector (export_gguf)", Shape::ControlVector),
    ("sae-lens", "SAE Lens features: a sparse autoencoder in SAELens' or Gemma Scope's layout", Shape::Autoencoder),
    ("peft-lora-adapter", "a PEFT/LoRA adapter directory (adapter_config.json, adapter_model.safetensors)", Shape::Peft),
    ("preferences-comparisons", "Preferences' exported pair set (trait_name, pairs of positive and negative)", Shape::PairSet),
];

/// The import plan's requirement number each adapter was listed under before adapters had
/// names, and the adapter's name: `discover` refuses the number, naming the name.
const RETIRED: &[(&str, &str)] = &[
    ("IMP-STER-01", "hugging-face-preferences"),
    ("IMP-STER-02", "parquet-or-arrow"),
    ("IMP-STER-03", "openai-fine-tuning"),
    ("IMP-STER-04", "sharegpt"),
    ("IMP-STER-05", "alpaca"),
    ("IMP-STER-06", "dpo"),
    ("IMP-STER-07", "repeng"),
    ("IMP-STER-08", "steering-vectors"),
    ("IMP-STER-09", "transformerlens"),
    ("IMP-STER-10", "nnsight"),
    ("IMP-STER-11", "sae-lens"),
    ("IMP-STER-12", "transformers-checkpoint"),
    ("IMP-STER-13", "gguf"),
    ("IMP-STER-14", "mlx-model"),
    ("IMP-STER-15", "pytorch-checkpoint"),
    ("IMP-STER-16", "hugging-face-cache"),
    ("IMP-STER-17", "peft-lora-adapter"),
    ("IMP-STER-18", "mlx-lora-adapter"),
    ("IMP-STER-19", "preferences-comparisons"),
    ("IMP-STER-20", "evaluator-verdicts"),
];

fn row(&(id, source, shape): &(&str, &str, Shape)) -> Value {
    let read_by = match shape {
        Shape::Examples => concat!(ster::own_program!(), " tune sft --examples <file> …"),
        Shape::Preference => concat!(ster::own_program!(), " pairs import --benchmark preference --source <file> …"),
        Shape::PairSet => concat!(ster::own_program!(), " workspace import <file>, or --pairs <file> on a command that reads pairs"),
        Shape::ControlVector => concat!(ster::own_program!(), " vector import --format gguf --input <file> …"),
        Shape::Autoencoder => concat!(ster::own_program!(), " vector sae feature --sae <directory> …, or vector sae rank"),
        Shape::Peft => concat!(ster::own_program!(), " tune import --peft <directory> …"),
    };
    json!({"adapter": id, "source": source, "kind": "E", "read_by": read_by, "found": false})
}

/// What the file of an artifact shape gives, counted, or why it gives
/// nothing: a control vector's directions, an autoencoder's features, a
/// PEFT adapter's pairs.
fn artifact_count(shape: Shape, path: &std::path::Path) -> Result<(usize, usize), String> {
    match shape {
        Shape::ControlVector => ster::workflow::control_vector_directions(path).map(|count| (count, 0)),
        Shape::Autoencoder => ster::sae::Autoencoder::read(&path.display().to_string(), None, None)
            .map(|autoencoder| (autoencoder.features, 0))
            .map_err(|error| format!("{error:#}")),
        Shape::Peft => peft_pairs(path),
        Shape::Examples | Shape::Preference | Shape::PairSet => unreachable!("only an artifact shape is counted here"),
    }
}

/// How many LoRA pairs the PEFT adapter directory `path` holds.
fn peft_pairs(path: &std::path::Path) -> Result<(usize, usize), String> {
    let config = path.join("adapter_config.json"); // decision-file: the PEFT adapter format's own file, read to count its pairs
    let text = std::fs::read_to_string(&config).map_err(|error| format!("{}: {error}", config.display()))?;
    let value: Value = dane::from_str(&text).map_err(|error| format!("{}: {error}", config.display()))?;
    match value.get("peft_type").and_then(Value::as_str) {
        Some("LORA") => {}
        other => return Err(format!("{}: peft_type is {other:?}, not \"LORA\"", config.display())),
    }
    let weights = path.join("adapter_model.safetensors");
    let tensors = tensory::safetensors::load(&weights, &tensory::Device::Cpu)
        .map_err(|error| format!("{}: {error}", weights.display()))?;
    Ok((tensors.keys().filter(|name| name.ends_with(".lora_A.weight")).count(), 0))
}

/// The pairs preference rows give and how many rows give none: a JSON list, else JSON Lines.
fn preference_pairs(text: &str) -> Result<(usize, usize), String> {
    let rows: Vec<Value> = match dane::from_str::<Value>(text) {
        Ok(Value::Array(rows)) => rows,
        Ok(row) => vec![row],
        // discarded: a text that is no single JSON row is read as JSON lines, whose own error is said
        Err(_) => wisent_formats::jsonl::read(text.as_bytes())
            .map(|rows| rows.into_iter().map(|row| row.value).collect())
            .map_err(|error| format!("it is neither a JSON list nor JSON Lines: {error}"))?,
    };
    let pairs = rows.iter().filter(|row| ster::pairs::benchmark::preference_pair(row).is_ok()).count();
    Ok((pairs, rows.len() - pairs))
}

pub(super) fn run(args: SourcesArgs) -> Result<()> {
    let Some(SourcesCommand::Discover { adapter, path }) = args.command else {
        if let Some(SourcesCommand::Share { answer }) = args.command {
            let kept = sharing::share(answer.map(|answer| answer == "yes")).map_err(|why| refuse(&SHARE_UNKEPT, &[("why", &why)]))?;
            return super::answer_document(&kept);
        }
        let adapters: Vec<Value> = ADAPTERS
            .iter()
            .map(row)
            .chain(models::MODELS.iter().map(models::row))
            .chain(named::NAMED.iter().map(named::row))
            .collect();
        return super::answer_document(&json!({"adapters": adapters, "all": args.all, "sharing": sharing::question()}));
    };
    let shown = path.display().to_string();
    if let Some((number, name)) = RETIRED.iter().find(|(number, _)| number.eq_ignore_ascii_case(&adapter)) {
        return Err(refuse(&ADAPTER_RENAMED, &[("adapter", &adapter), ("path", &shown), ("number", number), ("name", name)]));
    }
    if let Some(model) = models::MODELS.iter().find(|(id, _)| *id == adapter) {
        return super::answer_document(&models::discover(model, &path));
    }
    if let Some(listed) = named::NAMED.iter().find(|(id, ..)| *id == adapter) {
        return super::answer_document(&named::row(listed));
    }
    let Some(found) = ADAPTERS.iter().find(|(id, ..)| *id == adapter) else {
        let known: Vec<&str> = ADAPTERS
            .iter()
            .map(|(id, ..)| *id)
            .chain(models::MODELS.iter().map(|(id, _)| *id))
            .chain(named::NAMED.iter().map(|(id, ..)| *id))
            .collect();
        return Err(refuse(&ADAPTER_UNKNOWN, &[("adapter", &adapter), ("path", &shown), ("known", &known.join(", "))]));
    };
    let mut answer = row(found);
    answer["path"] = json!(shown);
    let read = match found.2 {
        Shape::Preference => {
            std::fs::read_to_string(&path).map_err(|error| format!("{shown}: {error}")).and_then(|text| preference_pairs(&text))
        }
        Shape::PairSet => ster::PairSet::load(&path).map(|set| (set.pairs.len(), 0)).map_err(|error| format!("{error:#}")),
        Shape::Examples => {
            ster::tune::ExampleSet::load(&path).map(|set| (set.examples.len(), 0)).map_err(|error| format!("{error:#}"))
        }
        shape => artifact_count(shape, &path),
    };
    let counted = match found.2 {
        Shape::Examples => "examples",
        Shape::Preference | Shape::PairSet | Shape::Peft => "pairs",
        Shape::ControlVector => "directions",
        Shape::Autoencoder => "features",
    };
    match read {
        Ok((given, left_out)) => {
            answer["found"] = json!(given > 0);
            answer[counted] = json!(given);
            answer["left_out"] = json!(left_out);
        }
        Err(why) => answer["why_not"] = json!(why),
    }
    // fallback: a read that failed counted nothing; why_not above says why.
    let given = answer[counted].as_u64().map(|given| given as usize).unwrap_or_default();
    let present = answer["found"] == json!(true);
    super::answer_document(&sharing::reported(answer, found.0, present, &[(counted, given)], "discovered"))
}

/// The checks `ster doctor --check` runs alone.
#[derive(Debug, Clone, Copy, Choice)]
pub(super) enum DoctorCheck {
    #[value(help = concat!("The model checkpoints on this machine and how ", ster::own_name!(), " reads them"))]
    ImportSources,
}

/// `ster doctor --check import-sources`: Ster moves no data in. The models the Hugging
/// Face hub cache keeps (`HF_HUB_CACHE`, else `HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`) are read where they are by `--model <org/name>`, so none
/// is outside; the example sets and preference rows are files a person names.
pub(super) fn doctor(check: DoctorCheck) -> Result<()> {
    let DoctorCheck::ImportSources = check;
    let cache = ster::runtime::hub::cache_dir();
    let in_place: Vec<Value> = Some(cache)
        .filter(|cache| cache.is_dir())
        .and_then(|cache| models::MODELS.iter().find(|(id, _)| *id == "hugging-face-cache").map(|model| models::discover(model, &cache)))
        .into_iter()
        .collect();
    super::answer_document(&json!({
        "check": "import-sources",
        "outside": [],
        "read_in_place": in_place,
        "note": "--model reads a checkpoint where it is; an example set, preference file or pair set is named to tune sft --examples, pairs import, or workspace import and --pairs",
    }))
}
