//! `ster tune distill`: the answers a steered model gives, trained into
//! adapters so the unsteered model with them answers the same way.
//!
//! The teacher is the base model steered by the named vectors at their
//! strengths; the student is the same base with fresh adapters. The teacher
//! answers every example's prompt (under its system turn when it has one,
//! through the chat template the student trains with), its answers replace
//! the examples' completions in a set written to `--distilled`, and that set
//! is trained on exactly as `ster tune sft` trains any set. This is
//! sequence-level distillation (Kim and Rush, arXiv 1606.07947) of a steered
//! teacher: the adapters learn the steered model's answers rather than its
//! per-token distribution, which keeps the run one supervised fine-tune with
//! every setting, checkpoint and refusal that has, and leaves the training
//! data on disk where it can be read before it is trusted.

use std::path::{Path, PathBuf};

use wisent_errors::Fallible as Result;
use dane::{Value, json};
use ster::{
    ExampleSet, GenerationOptions,
    failures::{
        file,
        refuse,
        tune::distill::{ANSWER_EMPTY, DISTILLED_OVER_SOURCE, EXAMPLE_UNSUPPORTED, TEACHER_UNSTEERED},
    },
    model::Scope,
    workflow,
};

use super::super::super::vectors::SteeringArgs;
use super::sft::{SftArgs, trained};
use crate::cli::input::{self, InputCheck};

/// What the distilled set is called in a refusal of it.
const DISTILLED: &str = "the distilled examples";

/// `ster tune distill`
#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct DistillArgs {
    /// The student: every flag of ster tune sft, its --examples the set whose
    /// prompts the teacher answers (their completions are replaced) and its
    /// --output the adapters trained on the answers.
    #[command(flatten)]
    #[data(flatten)]
    student: SftArgs,
    /// The teacher's steering: the vectors added at their strengths while
    /// it answers, and any directions written out.
    #[command(flatten)]
    #[data(flatten)]
    teacher: SteeringArgs,
    /// JSON file the teacher's answers are written to, in the shape of
    /// --examples, before the adapters are trained on them.
    #[arg(long)]
    distilled: PathBuf,
    /// The longest answer the teacher gives, in tokens.
    #[arg(long)]
    max_new_tokens: usize,
    /// The teacher's sampling temperature; zero takes the most likely token
    /// at every step.
    #[arg(long)]
    temperature: f64,
    /// The teacher's nucleus mass; omitted samples from the whole
    /// distribution.
    #[arg(long)]
    top_p: Option<f64>,
    /// How many prompts the teacher answers together in one forward pass
    /// through the generation engine; 1, one after the other, when left
    /// out. Each answer is the one it is alone, up to the last bit a product
    /// over several rows may round differently.
    #[arg(long)]
    #[data(default)]
    batch_rows: Option<std::num::NonZeroUsize>,
}

impl InputCheck for DistillArgs {
    fn check(&self) -> Result<()> {
        self.student.check()?;
        input::required_path(&self.distilled, "tune/distill distilled")
    }
}

pub(in crate::cli::tune) fn distill(args: DistillArgs) -> Result<Value> {
    let DistillArgs {
        student,
        teacher,
        distilled,
        max_new_tokens,
        temperature,
        top_p,
        batch_rows,
    } = args;
    // The steering and the examples are read before a weight is mapped, so
    // a teacher that is not steered, a wrong document or an example the
    // teacher cannot be asked costs no checkpoint load.
    let inputs = teacher.read()?;
    if inputs.vectors.is_empty() {
        return Err(refuse(&TEACHER_UNSTEERED, &[]));
    }
    if same_file(&student.examples, &distilled) {
        return Err(refuse(&DISTILLED_OVER_SOURCE, &[("path", &distilled.display().to_string())]));
    }
    let examples = ExampleSet::load(&student.examples)?;
    let count = examples.examples.len().to_string();
    for (index, example) in examples.examples.iter().enumerate() {
        let form = if !example.messages.is_empty() {
            Some("a conversation of several turns")
        } else if !example.images.is_empty() {
            Some("a prompt read beside images")
        } else {
            None
        };
        if let Some(form) = form {
            return Err(refuse(
                &EXAMPLE_UNSUPPORTED,
                &[("index", &index.to_string()), ("examples", &count), ("form", form)],
            ));
        }
    }
    let options = GenerationOptions {
        max_new_tokens,
        temperature,
        top_p,
        seed: student.seed,
        shaping: ster::Shaping::NONE,
    };
    let answers = {
        // The teacher is dropped before the student is loaded, so the two
        // never hold the checkpoint at once.
        let mut runtime = student.model.load_at(student.precision)?;
        runtime.set_chat_template(student.chat_template)?;
        teacher.warn_on_provenance(&runtime);
        let plan = runtime.steering_plan_composed(&inputs.steering(Scope::All))?.map(std::sync::Arc::new);
        let mut submissions = Vec::with_capacity(examples.examples.len());
        for example in &examples.examples {
            let tokens = match example.system.as_deref() {
                Some(system) => runtime.encode_conversation(&[
                    ster::chat::Message { role: "system", content: system },
                    ster::chat::Message { role: "user", content: &example.prompt },
                ])?,
                None => runtime.encode_prompt(&example.prompt)?,
            };
            submissions.push(ster::runtime::Submission { steering: plan.clone(), ..ster::runtime::Submission::new(tokens, options) });
        }
        workflow::progress(format!("the teacher answers {count} examples"));
        // fallback: no --batch-rows answers the examples one at a time.
        let rows = batch_rows.map_or(1, std::num::NonZeroUsize::get);
        runtime
            .sample_batch(submissions, rows, None)?
            .into_iter()
            .map(|completion| completion.text)
            .collect::<Vec<_>>()
    };
    let empty: Vec<usize> = answers
        .iter()
        .enumerate()
        .filter(|(_, answer)| answer.trim().is_empty())
        .map(|(index, _)| index)
        .collect();
    if let Some(first) = empty.first() {
        return Err(refuse(
            &ANSWER_EMPTY,
            &[
                ("index", &first.to_string()),
                ("empty", &empty.len().to_string()),
                ("examples", &count),
            ],
        ));
    }
    let rows: Vec<Value> = examples
        .examples
        .iter()
        .zip(&answers)
        .map(|(example, answer)| {
            let mut row = json!({ "prompt": example.prompt, "completion": answer });
            if let (Some(system), Value::Object(fields)) = (&example.system, &mut row) {
                fields.insert("system".to_owned(), Value::from(system.as_str()));
            }
            row
        })
        .collect();
    let set = json!({ "name": examples.name, "examples": rows });
    write_set(&distilled, &set)?;
    workflow::progress(format!("wrote {count} distilled examples to {}", distilled.display()));
    let note = json!({
        "examples": student.examples.display().to_string(),
        "distilled": distilled.display().to_string(),
        "vectors": inputs.paths().iter().map(|path| path.display().to_string()).collect::<Vec<_>>(),
        "strengths": inputs.strengths.iter().map(|strength| strength.spell()).collect::<Vec<_>>(),
        "ablated": inputs.ablated_paths().iter().map(|path| path.display().to_string()).collect::<Vec<_>>(),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
    });
    trained(student.reading(distilled), Some(("distill", note)))
}

/// Whether `left` and `right` name one file: the same path, or, when both
/// exist, the same file reached two ways.
fn same_file(left: &Path, right: &Path) -> bool {
    left == right
        || matches!(
            (left.canonicalize(), right.canonicalize()),
            (Ok(left), Ok(right)) if left == right
        )
}

/// Writes the distilled `set` to `path`, creating its directory.
fn write_set(path: &Path, set: &Value) -> Result<()> {
    let left = "no adapter was trained";
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        // lifetime: the directory of the distilled set the operator names, kept as theirs.
        std::fs::create_dir_all(parent).map_err(|error| {
            file::write::refusal("creating the directory of", DISTILLED, path, left, &error)
        })?;
    }
    // lifetime: the distilled set the operator names, kept until the operator removes it.
    std::fs::write(path, ster::json::pretty(set))
        .map_err(|error| file::write::refusal("writing", DISTILLED, path, left, &error))
}
