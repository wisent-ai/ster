//! How a run trained by several processes fails (src/distributed): the
//! world its flags declare, the rendezvous where its ranks meet, and the ring
//! their gradients and weights travel around once they have met. A failure
//! of one rank fails every rank, each naming the rank that failed.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

const SAME_COMMAND: &str = "start every rank with the same command and data, differing only in --world-rank";

pub static RANK_OUTSIDE: Cause = Cause {
    id: "rank-outside",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "joining the run's {world} ranks",
    cause: "--world-rank {rank} names no rank of a world of {world}; ranks count from 0 to {last}",
    observed: "--world-size {world} --world-rank {rank}",
    remedy: "give each of the {world} processes its own --world-rank from 0 to {last}",
    test: "tests/tuning/ranks/distributed.sh::a_rank_outside_the_world_is_refused",
};

pub static RENDEZVOUS_UNBOUND: Cause = Cause {
    id: "rendezvous-unbound",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "listening for the run's other ranks at {address} as rank 0",
    cause: "rank 0 cannot listen at the --rendezvous address, so no other rank can join it",
    observed: "--rendezvous {address}; the system answered: {error}",
    remedy: "give --rendezvous a host:port of this machine that no other program listens on, the same on every rank",
    test: "tests/tuning/ranks/distributed.sh::a_rendezvous_rank_zero_cannot_listen_at_is_refused",
};

pub static RENDEZVOUS_UNREACHABLE: Cause = Cause {
    id: "rendezvous-unreachable",
    code: Code::Unanswered,
    usage: false,
    exit: None,
    failed: "joining rank 0 at {address} as rank {rank}",
    cause: "rank 0 did not answer at the --rendezvous address within --rank-timeout {timeout} seconds",
    observed: "--rendezvous {address}; the last attempt: {error}",
    remedy: "start rank 0 with the same --rendezvous, or give --rank-timeout room for it to start",
    test: "tests/tuning/ranks/distributed.sh::a_rank_zero_that_never_starts_is_named",
};

pub static RANKS_MISSING: Cause = Cause {
    id: "ranks-missing",
    code: Code::Unanswered,
    usage: false,
    exit: None,
    failed: "waiting at {address} for the run's {world} ranks",
    cause: "rank {missing} did not join within --rank-timeout {timeout} seconds",
    observed: "joined: {joined}; missing: {missing}",
    remedy: "start every rank from 0 to {last} with --rendezvous {address}, or give --rank-timeout room for them to start",
    test: "tests/tuning/ranks/distributed.sh::a_rank_that_never_joins_is_named",
};

pub static WORLD_DISAGREES: Cause = Cause {
    id: "world-disagrees",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "admitting rank {rank} to the run at {address}",
    cause: "rank {rank} declares a world of {declared} ranks and rank 0 a world of {world}",
    observed: "rank {rank}: --world-size {declared}; rank 0: --world-size {world}",
    remedy: SAME_COMMAND,
    test: "tests/tuning/ranks/distributed.sh::ranks_that_disagree_on_the_world_size_are_refused",
};

pub static RANK_TWICE: Cause = Cause {
    id: "rank-twice",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "admitting rank {rank} to the run at {address}",
    cause: "two processes declare --world-rank {rank}, so one rank of the world has two processes and another none",
    observed: "--world-rank {rank} joined from {first} and from {second}",
    remedy: "give each process its own --world-rank from 0 to {last}",
    test: "tests/tuning/ranks/distributed.sh::two_processes_with_one_rank_are_refused",
};

pub static RANK_FAILED: Cause = Cause {
    id: "rank-failed",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "{phase} as rank {rank}",
    cause: "rank {failed} stopped, so the run's ranks can no longer take a step together and every rank stops",
    observed: "{observed}",
    remedy: "read rank {failed}'s own refusal on its standard error, repair what it names, and start every rank again, with --resume when a checkpoint was written",
    test: "tests/tuning/ranks/distributed.sh::a_rank_that_fails_is_named_by_the_others",
};

pub static RANK_SILENT: Cause = Cause {
    id: "rank-silent",
    code: Code::Unanswered,
    usage: false,
    exit: None,
    failed: "{phase} as rank {rank}",
    cause: "rank {failed} sent nothing for --rank-timeout {timeout} seconds: it, or a rank waiting on another before it in the ring, stopped answering",
    observed: "waiting on rank {failed} at {address} since the step began",
    remedy: "find what holds rank {failed} (a stopped process, a full disk, a lost link), or give --rank-timeout room for the slowest step, then start every rank again with --resume",
    test: "tests/tuning/ranks/distributed.sh::a_rank_that_stops_answering_is_named",
};

pub static RANKS_DIVERGE: Cause = Cause {
    id: "ranks-diverge",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "{phase} as rank {rank}",
    cause: "rank {failed} sent {sent} values where this rank holds {held}: the two ranks train different tensors",
    observed: "rank {failed}: {sent} values; rank {rank}: {held} values",
    remedy: SAME_COMMAND,
    test: "tests/tuning/ranks/distributed.sh::ranks_training_different_adapters_are_refused",
};

pub static COLLECTIVE_FAILED: Cause = Cause {
    id: "collective-failed",
    code: Code::InfraDown,
    usage: false,
    exit: None,
    failed: "{phase} over NCCL as rank {rank} of {world}",
    cause: "NCCL refused the collective on this rank's CUDA device",
    observed: "NCCL answered: {error}",
    remedy: "check that every rank sees its own CUDA device and that NCCL's library is installed on every machine (NCCL_DEBUG=INFO says where it stops), then start every rank again with --resume",
    test: "tests/tuning/ranks/nccl.sh::a_collective_nccl_refuses_is_named",
};

/// Joining the run's ranks at the rendezvous and every collective step after.
pub static RANKS: Operation = Operation {
    id: "ster.tune.ranks",
    entries: &[],
    uses: &[],
    summary: "join a run's ranks at the rendezvous rank 0 listens at, link them into a ring, average each step's gradients around it and share the weights each rank updates, every rank failing with the rank that failed named",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &RANK_OUTSIDE,
        &RENDEZVOUS_UNBOUND,
        &RENDEZVOUS_UNREACHABLE,
        &RANKS_MISSING,
        &WORLD_DISAGREES,
        &RANK_TWICE,
        &RANK_FAILED,
        &RANK_SILENT,
        &RANKS_DIVERGE,
        &COLLECTIVE_FAILED,
    ],
};
