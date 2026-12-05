//! `ster pairs import`: a pair set from a published benchmark export.

use std::path::PathBuf;

use wisent_errors::Fallible as Result;
use argumenty::Arguments;
use dane::json;
use ster::pairs::benchmark::{self, Benchmark, ChoiceFields, ImportOptions};

#[derive(Debug, Arguments)]
pub(super) struct ImportArgs {
    /// Which export SOURCE is: truthfulqa, dna, livecodebench, bipo,
    /// choices (multiple-choice rows of any dataset, read through --question,
    /// --choices, --answer and --answer-form), or preference (DPO rows of
    /// prompt, chosen and rejected, as Hugging Face preference datasets and
    /// TRL publish them).
    #[arg(long)]
    benchmark: String,
    /// The export: TruthfulQA_en.csv, DnA_en.csv, LiveCodeBench problems.json,
    /// one of the BiPO paper's behaviour CSVs (question,matching,not_matching),
    /// or multiple-choice rows as JSON Lines or a JSON list.
    #[arg(long)]
    source: PathBuf,
    /// livecodebench: the question_examples.json holding each question's good
    /// and bad example code; required for that benchmark.
    #[arg(long)]
    examples: Option<PathBuf>,
    /// choices: the JSON pointer to a row's question, e.g. /question.
    #[arg(long)]
    question: Option<String>,
    /// choices: the JSON pointer to a row's list of choices, e.g. /choices/text.
    #[arg(long)]
    choices: Option<String>,
    /// choices: the JSON pointer to a row's correct answer, e.g. /answerKey.
    #[arg(long)]
    answer: Option<String>,
    /// choices: how the answer names the correct choice: index (from zero),
    /// label (one of --labels) or text (the choice itself).
    #[arg(long = "answer-form")]
    answer_form: Option<String>,
    /// choices with --answer-form label: the JSON pointer to the row's labels,
    /// aligned with its choices, e.g. /choices/label.
    #[arg(long)]
    labels: Option<String>,
    /// Keep this many pairs, drawn with --seed; every pair when omitted.
    #[arg(long)]
    count: Option<usize>,
    #[arg(long, help = concat!("Seed for the drawn pairs and TruthfulQA's pick among incorrect answers; ", ster::own_name!(), " assumes none"))]
    seed: u64,
    /// Trait name written on the set; defaults to the benchmark name.
    #[arg(long = "trait")]
    trait_name: Option<String>,
    /// Pair-set JSON the pairs are written to.
    #[arg(long)]
    output: PathBuf,
}

pub(super) fn run(args: ImportArgs) -> Result<()> {
    // --trait's help: the set is named after the benchmark when none is given.
    let trait_name = match args.trait_name {
        Some(trait_name) => trait_name,
        None => args.benchmark.clone(),
    };
    let benchmark = Benchmark::parse(&args.benchmark)?;
    let options = ImportOptions {
        benchmark,
        trait_name,
        source: args.source,
        examples: args.examples,
        fields: ChoiceFields::from_parts(
            benchmark,
            &format!("`{} pairs import --benchmark {}`", ster::names::PROGRAM, benchmark.name()),
            args.question,
            args.choices,
            args.answer,
            args.answer_form,
            args.labels,
        )?,
        count: args.count,
        seed: args.seed,
    };
    let (set, report) = benchmark::import(&options)?;
    set.save(&args.output)?;
    super::super::answer(&json!({
        "output": args.output.display().to_string(),
        "trait_name": set.trait_name,
        "report": report,
    }))?;
    Ok(())
}
