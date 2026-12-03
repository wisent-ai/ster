//! How a full-parameter run split across tensor-parallel ranks or sharded
//! across data-parallel ranks fails (src/distributed/parallel and
//! src/distributed/shard): the mesh its flags declare, ranks started with
//! different splits, a decoder the split cannot divide, a projection read
//! some other way than the split goes through, and a run whose ranks
//! cannot sample or read rewards in step.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static MESH_INDIVISIBLE: Cause = Cause {
    id: "mesh-indivisible",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "laying out the run's {world} ranks",
    cause: "--world-size {world} is not a multiple of --tensor-parallel {tensor}, so the ranks cannot form whole tensor-parallel groups",
    observed: "--world-size {world} --tensor-parallel {tensor}",
    remedy: "give --world-size a multiple of --tensor-parallel: data-parallel groups times tensor-parallel ranks",
    test: "tests/tuning/ranks/parallel.sh::a_world_that_is_no_multiple_of_the_split_is_refused",
};

pub static SPLIT_DISAGREES: Cause = Cause {
    id: "split-disagrees",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "admitting rank {rank} to the run at {address}",
    cause: "rank {rank} splits every projection across {declared} tensor-parallel ranks and rank 0 across {tensor}, so the ranks would hold slices of different widths",
    observed: "rank {rank}: --tensor-parallel {declared}; rank 0: --tensor-parallel {tensor}",
    remedy: "start every rank with the same --tensor-parallel",
    test: "tests/tuning/ranks/parallel.sh::ranks_that_disagree_on_the_split_are_refused",
};

pub static PARALLEL_UNFULL: Cause = Cause {
    id: "parallel-unfull",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject} with {flag}",
    cause: "{flag} splits or shards the base weights a full-parameter run trains, and this run trains adapters",
    observed: "{flag} without --full",
    remedy: "add --full, or leave {flag} out to train adapters data-parallel",
    test: "tests/tuning/ranks/parallel.sh::a_split_without_full_is_refused",
};

pub static TP_UNSPLITTABLE: Cause = Cause {
    id: "tp-unsplittable",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "splitting {model} across {tensor} tensor-parallel ranks",
    cause: "{model} has {features}, which the column and row split of separate query, key, value, output, gate, up and down projections does not divide",
    observed: "{features}",
    remedy: "train {model} with --tensor-parallel 1, data-parallel or with --shard-parameters",
    test: "tests/tuning/ranks/parallel.sh::a_decoder_the_split_cannot_divide_is_refused",
};

pub static TP_INDIVISIBLE: Cause = Cause {
    id: "tp-indivisible",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "splitting {model} across {tensor} tensor-parallel ranks",
    cause: "{what} is {count}, which {tensor} ranks cannot share in equal whole parts",
    observed: "{what}: {count}; --tensor-parallel {tensor}",
    remedy: "give --tensor-parallel a divisor of {count}",
    test: "tests/tuning/ranks/parallel.sh::a_split_that_does_not_divide_the_heads_is_refused",
};

pub static PARALLEL_UNREACHED: Cause = Cause {
    id: "parallel-unreached",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "checking that every split or sharded weight of {model} is read through the projection it is split for",
    cause: "{count} of the {total} split or sharded projections were not read through it during a forward pass, or the pass's logits were not finite: the decoder reads those weights some other way, and a step would train a weight the decoder does not compute with",
    observed: "unread: {unread}; logits finite: {finite}",
    remedy: "train {model} without --tensor-parallel and --shard-parameters",
    test: "src/distributed/parallel/probe.rs::a_projection_read_outside_the_split_is_refused",
};

pub static SHARDED_SAMPLING: Cause = Cause {
    id: "sharded-sampling",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization with --shard-parameters",
    cause: "a rank that samples its own rollouts with sharded weights would gather every projection's weight from the other ranks once per sampled token, and the ranks' rollouts end at different lengths",
    observed: "--shard-parameters without --rollout-server",
    remedy: concat!("give --rollout-server the address of a `", crate::own_program!(), " serve --weights-token-env NAME` of the same model, which samples the rollouts and takes every step's weights"),
    test: "tests/tuning/ranks/parallel.sh::sharded_policy_optimization_without_a_rollout_server_is_refused",
};

pub static PARALLEL_EXTERNAL: Cause = Cause {
    id: "parallel-external",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization across {tensor} tensor-parallel ranks",
    cause: "the rewards come from {source}, which every tensor-parallel rank of a group would ask on its own, and ranks that read different rewards would step their slices of one model toward different policies",
    observed: "--tensor-parallel {tensor} with rewards from {source}",
    remedy: "score with the length reward or a reward artifact, or train with --tensor-parallel 1",
    test: "tests/tuning/ranks/parallel.sh::tensor_parallel_policy_optimization_against_an_outside_service_is_refused",
};

/// Splitting and sharding a full-parameter run's projections.
pub static PARALLEL: Operation = Operation {
    id: "ster.tune.parallel",
    entries: &[],
    uses: &[],
    summary: "lay the ranks out as data-parallel groups of tensor-parallel ranks, split each projection by columns or rows across a tensor-parallel group, shard it across a data-parallel group, and keep every rank's collectives in step",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &MESH_INDIVISIBLE,
        &SPLIT_DISAGREES,
        &PARALLEL_UNFULL,
        &TP_UNSPLITTABLE,
        &TP_INDIVISIBLE,
        &PARALLEL_UNREACHED,
        &SHARDED_SAMPLING,
        &PARALLEL_EXTERNAL,
    ],
};
