//! Adapters chosen per forward pass: several LoRA adapters served over one
//! base (`ster serve --lora name=path`), each request sampled under the one
//! its `model` names.
//!
//! Every adapted projection keeps its place in the model ([`Site`]) beside
//! the adapter it was loaded with. A pass run inside [`with`] applies the
//! chosen set's adapter at each place instead — none where the set adapts
//! nothing — and a pass outside it the loaded one, so every path that never
//! chooses runs exactly as it ran before served adapters existed. The
//! choice is held for the thread running the pass, the way a distributed
//! projection hook is, so it reaches every projection without threading a
//! parameter through each layer's forward.
//!
//! The factors are never folded into the base weights: rows of different
//! adapters step in different passes over the same base, and a pass costs
//! the base product plus the chosen set's two low-rank products.

use std::cell::RefCell;
use std::sync::Arc;

use super::{Adapter, Adapters, Target};

thread_local! {
    /// The adapter set the pass running on this thread is sampled under.
    static CHOSEN: RefCell<Option<Arc<Adapters>>> = const { RefCell::new(None) };
}

/// Puts the previous choice back however the pass it was made for ends.
struct Restore(Option<Arc<Adapters>>);

impl Drop for Restore {
    fn drop(&mut self) {
        let previous = self.0.take();
        CHOSEN.with(|chosen| *chosen.borrow_mut() = previous);
    }
}

/// Runs `pass` under `set` in place of every loaded adapter, or as loaded
/// when `set` is `None`.
pub fn with<T>(set: Option<&Arc<Adapters>>, pass: impl FnOnce() -> T) -> T {
    let Some(set) = set else {
        return pass();
    };
    let _restore = Restore(CHOSEN.with(|chosen| chosen.replace(Some(Arc::clone(set)))));
    pass()
}

/// An adapted projection's place — its layer and target — and the adapter
/// loaded there, if any.
#[derive(Debug, Clone)]
pub struct Site {
    layer: usize,
    target: Target,
    loaded: Option<Adapter>,
}

impl Site {
    /// The place `(layer, target)`, with the adapter `adapters` holds there.
    pub fn at(adapters: &Adapters, layer: usize, target: Target) -> Self {
        Self { layer, target, loaded: adapters.get(layer, target).cloned() }
    }

    /// The adapter this pass applies here: the chosen set's when a set was
    /// chosen, the loaded one otherwise. A clone holds the same tensors, so
    /// a trained adapter's gradient still reaches its variables.
    pub fn chosen(&self) -> Option<Adapter> {
        CHOSEN.with(|chosen| match chosen.borrow().as_ref() {
            Some(set) => set.get(self.layer, self.target).cloned(),
            None => self.loaded.clone(),
        })
    }
}
