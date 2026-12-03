//! The flags every `ster tune train` objective takes to fit a long context
//! in memory: tiled attention and activation checkpointing
//! (docs/guide/tuning/fine-tuning.md#long-contexts).

use ster::{Runtime, model::Memory};

use crate::cli::input::{InputCheck, TileArgs};

#[derive(Debug, argumenty::Arguments, dane::FromData)]
#[data(rename_all = "camelCase")]
pub(crate) struct MemoryArgs {
    #[command(flatten)]
    #[data(flatten)]
    tiles: TileArgs,
    /// Keep only each layer's input during a training pass and run the
    /// layer again during the backward pass, instead of keeping every
    /// activation the backward pass reads.
    #[arg(long)]
    #[data(default)]
    checkpoint_activations: bool,
}

impl InputCheck for MemoryArgs {
    fn check(&self) -> wisent_errors::Fallible<()> {
        self.tiles.check()
    }
}

impl MemoryArgs {
    /// Sets these flags on the loaded `runtime`, refused before any pass
    /// when its network cannot take them.
    pub(in crate::cli) fn apply(self, runtime: &mut Runtime) -> wisent_errors::Fallible<()> {
        runtime.set_memory(Memory {
            tiles: self.tiles.tiles(),
            checkpoint_activations: self.checkpoint_activations,
        })
    }
}
