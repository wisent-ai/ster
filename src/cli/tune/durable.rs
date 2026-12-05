//! The flags every `ster tune train` objective takes to keep its state
//! during a run, to continue a run that stopped, and to share a run among
//! several processes.

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::time::Duration;

use ster::{
    distributed::{Split, World},
    failures::{refuse, request::unpaired, tune::parallel::PARALLEL_UNFULL},
    tune,
};

use crate::cli::input::{self, InputCheck};

#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct DurableArgs {
    /// Directory the run writes its checkpoint to every --checkpoint-every
    /// steps: the adapter, the optimizer's moments and steps, and where the
    /// run stands. Only the newest checkpoint is kept, and each is also sent
    /// to Stado's object store as `stado://ster/runs/<directory name>/`.
    /// Without it, and without --checkpoint-after, the run keeps no
    /// checkpoint: a run that stops then loses every step it took.
    #[arg(long, requires = "checkpoint_every", conflicts_with = "checkpoint_after")]
    checkpoint: Option<PathBuf>,
    #[arg(long, requires = "checkpoint", help = concat!("Steps between two checkpoints; ", ster::own_name!(), " assumes none"))]
    checkpoint_every: Option<NonZeroUsize>,
    /// Milliseconds of work between two checkpoints: the run checkpoints into
    /// the --resume directory, or a new one under ~/.ster/runs/, after the
    /// first step that ends this much work past the last checkpoint (the
    /// start, for the first). No interval is assumed: a run given neither
    /// this nor --checkpoint keeps none.
    #[arg(long, conflicts_with = "checkpoint")]
    checkpoint_after: Option<NonZeroU64>,
    /// Checkpoint directory of a stopped run to continue: the run started now
    /// must be the same run (model, revision, data, options, seed), and is
    /// refused naming every field that differs. A whole checkpoint continues
    /// on any number of ranks and any split; one written with
    /// --sharded-checkpoint only on the world size and split it was written
    /// with. A directory this host does not hold is fetched first from
    /// `stado://ster/runs/<its name>/`, where its run sent its checkpoints.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Every rank writes the part of each checkpoint it holds, beside a
    /// manifest of how each tensor is cut, rather than rank 0 gathering the
    /// whole of it.
    #[arg(long, requires = "checkpoint")]
    #[data(default)]
    sharded_checkpoint: bool,
    /// Processes training this run together, each started with the same
    /// command but its own --world-rank: each takes a shard of every step
    /// and the gradients are averaged, so they step the same weights.
    #[arg(long, requires_all = ["world_rank", "rendezvous", "rank_timeout"])]
    world_size: Option<NonZeroUsize>,
    /// This process's rank, from 0 to --world-size minus 1. Rank 0 listens
    /// at --rendezvous and writes the checkpoints and the output.
    #[arg(long, requires = "world_size")]
    world_rank: Option<usize>,
    /// host:port rank 0 listens at and every other rank connects to.
    #[arg(long, requires = "world_size")]
    rendezvous: Option<String>,
    /// Seconds one rank waits for another, at the rendezvous and at every
    /// step, before the run fails naming the rank it waited on; give it room
    /// for the slowest step and checkpoint.
    #[arg(long, requires = "world_size")]
    rank_timeout: Option<NonZeroU64>,
    /// With --full: ranks every attention and feed-forward projection is
    /// split across (Megatron-LM's column and row splits); adjacent ranks
    /// form one split, and --world-size is a multiple of it.
    #[arg(long, requires = "world_size")]
    tensor_parallel: Option<NonZeroUsize>,
    /// With --full: each data-parallel rank stores only its shard of every
    /// projection's weight, gathered when a pass reads it, and of its
    /// gradient and moments (ZeRO stage 3).
    #[arg(long, requires = "world_size")]
    #[data(default)]
    shard_parameters: bool,
    /// AdamW's decoupled weight decay, at least 0; 0.01, PyTorch's and
    /// Candle's AdamW default, when left out.
    #[arg(long, allow_hyphen_values = true)]
    weight_decay: Option<f64>,
    /// The decay rate of AdamW's first moment, from 0 up to but not
    /// including 1; 0.9 when left out.
    #[arg(long)]
    adam_beta1: Option<f64>,
    /// The decay rate of AdamW's second moment, from 0 up to but not
    /// including 1; 0.999 when left out.
    #[arg(long)]
    adam_beta2: Option<f64>,
    /// The term added to AdamW's denominator, above 0; 1e-8 when left out.
    #[arg(long)]
    adam_epsilon: Option<f64>,
}

impl InputCheck for DurableArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        if let Some(path) = &self.checkpoint {
            input::required_path(path, "checkpoint")?;
        }
        if let Some(path) = &self.resume {
            input::required_path(path, "resume")?;
        }
        let shown = |path: &std::path::Path| path.display().to_string();
        match (&self.checkpoint, &self.checkpoint_every) {
            (Some(path), None) => return Err(unpaired("tune", "checkpoint", &shown(path), "checkpointEvery")),
            (None, Some(every)) => return Err(unpaired("tune", "checkpointEvery", &every.to_string(), "checkpoint")),
            _ => {}
        }
        if self.sharded_checkpoint && self.checkpoint.is_none() {
            return Err(unpaired("tune", "shardedCheckpoint", "true", "checkpoint"));
        }
        let Some(size) = self.world_size else {
            let given = [
                ("worldRank", self.world_rank.map(|rank| rank.to_string())),
                ("rendezvous", self.rendezvous.clone()),
                ("rankTimeout", self.rank_timeout.map(|timeout| timeout.to_string())),
                ("tensorParallel", self.tensor_parallel.map(|tensor| tensor.to_string())),
                ("shardParameters", self.shard_parameters.then(|| true.to_string())),
            ];
            return match given.into_iter().find_map(|(field, value)| Some((field, value?))) {
                Some((field, value)) => Err(unpaired("tune", field, &value, "worldSize")),
                None => Ok(()),
            };
        };
        let missing = [
            ("worldRank", self.world_rank.is_none()),
            ("rendezvous", self.rendezvous.is_none()),
            ("rankTimeout", self.rank_timeout.is_none()),
        ];
        if let Some((field, _)) = missing.into_iter().find(|(_, absent)| *absent) {
            return Err(unpaired("tune", "worldSize", &size.to_string(), field));
        }
        World::mesh_of(size, self.split().tensor)?;
        // fallback: never taken; worldRank was checked present just above.
        World::check(self.world_rank.unwrap_or_default(), size)
    }
}

impl DurableArgs {
    /// How the run splits and shards its weights.
    fn split(&self) -> Split {
        // fallback: no --tensor-parallel named splits each layer over one rank.
        Split { tensor: self.tensor_parallel.unwrap_or(NonZeroUsize::MIN), shard_parameters: self.shard_parameters }
    }

    /// The run's durable state and the ranks it is shared by: this process
    /// joins the others at the rendezvous here, so a rank that cannot be
    /// started fails every rank before any of them loads a model. `full`
    /// says the run trains every base weight, which a split or a sharding
    /// of the weights needs; `subject` names the run a refusal names.
    pub(in crate::cli) fn durable(self, full: bool, subject: &str) -> wisent_errors::Fallible<tune::Durable> {
        // The optimizer's settings read no model and no data, so a wrong one
        // is refused before the rendezvous and before a weight is mapped.
        // fallback: a setting left out is AdamW's standard one, recorded in
        // the report as every given one is.
        let standard = tune::AdamSettings::STANDARD;
        let adam = tune::AdamSettings {
            // fallback: a setting not given keeps the standard AdamW one
            weight_decay: self.weight_decay.unwrap_or(standard.weight_decay),
            beta1: self.adam_beta1.unwrap_or(standard.beta1),
            beta2: self.adam_beta2.unwrap_or(standard.beta2),
            epsilon: self.adam_epsilon.unwrap_or(standard.epsilon),
        };
        adam.check(subject)?;
        let split = self.split();
        let flag = match (split.tensor.get() > 1, split.shard_parameters) {
            (true, _) => Some("--tensor-parallel"),
            (false, true) => Some("--shard-parameters"),
            (false, false) => None,
        };
        if let Some(flag) = flag.filter(|_| !full) {
            return Err(refuse(&PARALLEL_UNFULL, &[("subject", subject), ("flag", flag)]));
        }
        let world = match (self.world_size, self.world_rank, self.rendezvous, self.rank_timeout) {
            (Some(size), Some(rank), Some(address), Some(timeout)) => {
                World::join(&address, rank, size, split, Duration::from_secs(timeout.get()))?
            }
            _ => World::single(),
        };
        let checkpoint = match (self.checkpoint, self.checkpoint_every, self.checkpoint_after) {
            (Some(directory), Some(every), _) => Some((directory, tune::Cadence::Steps(every))),
            // A cadence by working time, in the run it continues or a
            // directory of its own, only when the user names its interval.
            (None, _, Some(after)) => Some((
                // fallback: a run that continues none checkpoints into a new directory of its own under ~/.ster/runs/, as --checkpoint-after documents.
                self.resume.clone().unwrap_or_else(tune::default_directory),
                tune::Cadence::Working(Duration::from_millis(after.get())),
            )),
            _ => None,
        };
        Ok(tune::Durable {
            checkpoint,
            // The working time a checkpoint is due after counts from here.
            since: std::sync::Arc::new(std::sync::Mutex::new(Some(std::time::Instant::now()))),
            resume: self.resume,
            world,
            full,
            sharded_checkpoint: self.sharded_checkpoint,
            adam,
        })
    }
}
