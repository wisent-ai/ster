//! Dynamic sampling (`--resample-uniform-groups`; DAPO, arXiv:2503.14476,
//! section 3.2): a group whose rewards are all equal has advantages of
//! exactly zero and teaches only its KL term, so it is dropped, and more
//! prompts are drawn until the step holds `--groups-per-step` groups whose
//! rewards differ.
//!
//! A round draws `--accumulation` prompts first, then the shortfall, from
//! the rest of the pass in its order, at most `--max-extra-draws` beyond
//! the first; when the cap is spent first the run is refused by name
//! (`resample-cap-reached`) rather than stepping on fewer groups than it
//! declared. A pass that runs out of prompts first steps on what it found,
//! as the last batch of a pass always could be short. Groups found beyond
//! `--groups-per-step` are left unused, the ranks keeping theirs in data
//! order. Every count is summed over the ranks, so every rank draws, stops
//! and refuses at the same point.

use wisent_errors::Fallible as Result;

use super::super::Resample;
use super::super::super::group::Group;
use super::{Drawn, Ranks, Sample, Session, draw, run, summed};
use crate::failures::{refuse, tune::updates::RESAMPLE_CAP_REACHED};

/// The round's groups whose rewards differ, drawn from `rest`, the pass's
/// prompts not yet drawn.
pub(super) fn informative(
    session: &mut Session<'_>,
    rest: &[usize],
    resample: Resample,
    sample: &mut impl Sample,
) -> Result<Drawn> {
    let wanted = resample.groups_per_step;
    let mut taken = session.options.accumulation.min(rest.len());
    let mut block = &rest[..taken];
    let (mut kept, mut dropped, mut extra) = (Vec::new(), usize::MIN, usize::MIN);
    loop {
        let slots = run::shard_slots(session.optimizer, block);
        let groups = draw(session, &slots, &mut *sample)?;
        for (index, group) in slots.into_iter().zip(groups) {
            if group.spread > 0.0 {
                kept.push((index, group));
            } else {
                dropped += 1;
            }
        }
        let found = summed(session.optimizer, vec![kept.len() as f32], "counting the groups whose rewards differ")?;
        // fallback: an exchange that answers no count counted none.
        let global = found.first().map_or(usize::MIN, |count| *count as usize);
        if global >= wanted || taken == rest.len() {
            return trim(session, kept, global, wanted, taken, dropped);
        }
        let room = resample.max_extra_draws - extra;
        if room == usize::MIN {
            return Err(refuse(
                &RESAMPLE_CAP_REACHED,
                &[
                    ("step", &(session.optimizer.rates.len() + 1).to_string()),
                    ("cap", &resample.max_extra_draws.to_string()),
                    ("kept", &global.to_string()),
                    ("wanted", &wanted.to_string()),
                    ("drawn", &taken.to_string()),
                    ("dropped", &dropped.to_string()),
                ],
            ));
        }
        let next = (wanted - global).min(room).min(rest.len() - taken);
        block = &rest[taken..taken + next];
        taken += next;
        extra += next;
    }
}

/// `kept`, this rank's groups whose rewards differ, of the `global` every
/// rank found together, cut so the ranks hold `wanted` between them.
fn trim(
    session: &Session<'_>,
    mut kept: Vec<(usize, Group)>,
    global: usize,
    wanted: usize,
    taken: usize,
    dropped: usize,
) -> Result<Drawn> {
    if global > wanted {
        let world = &session.optimizer.world;
        let mut own = vec![0f32; world.group_size(Ranks::Data)];
        let position = world.group_position(Ranks::Data);
        own[position] = kept.len() as f32;
        let counts = summed(session.optimizer, own, "counting each rank's groups whose rewards differ")?;
        let before: usize = counts[..position].iter().map(|count| *count as usize).sum();
        kept.truncate(wanted.saturating_sub(before));
    }
    Ok(Drawn {
        taken,
        groups: kept,
        dropped,
        global: global.min(wanted),
    })
}
