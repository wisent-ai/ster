//! The batched forwards: many right-padded sequences in one pass, for
//! training and scoring several examples at once — and the one-sequence
//! passes that read images, beside the batched ones that do.

use wisent_errors::Fallible as Result;
use tensory::Tensor;

use crate::model::{ForwardOutput, Images, Mode, Route, SteeringPlan};

use super::super::Runtime;

impl Runtime {
    /// One differentiable forward over several sequences at once, returning
    /// logits `[batch, width, vocab]` where `width` is the longest row.
    ///
    /// Row `r`'s real logits are its first `rows[r].len()` positions: the
    /// padding is on the right, so every row is sliced from the front to its
    /// own length, which is the same offset convention a single-sequence
    /// forward already hands back.
    pub fn forward_train_rows(&self, rows: &[&[u32]]) -> Result<Tensor> {
        self.row_logits(
            rows,
            Mode::TRAIN,
            "a training forward pass needs at least one token",
        )
    }

    /// [`Runtime::forward_train_rows`] with `images` in the pass's cache,
    /// set before the pass so every row's image positions read them.
    pub fn forward_train_image_rows(&self, rows: &[&[u32]], images: Images) -> Result<Tensor> {
        self.forward_rows(
            rows,
            None,
            Some(images),
            Mode::TRAIN,
            "a training forward pass needs at least one token",
        )?
        .into_logits(Mode::TRAIN.readout)
    }

    /// [`Runtime::forward_train`] with `images` filling the sequence's
    /// image tokens: logits `[1, n, vocab]`.
    pub fn forward_train_image(&self, ids: &[u32], images: Images) -> Result<Tensor> {
        self.forward_once_images(ids, Mode::TRAIN, "a training forward pass needs at least one token", Some(images))?
            .into_logits(Mode::TRAIN.readout)
    }

    /// [`Runtime::forward_scored`] with `images` filling the sequence's
    /// image tokens: logits `[1, n, vocab]`, no autograd tape.
    pub fn forward_scored_image(&self, ids: &[u32], route: Route, images: Images) -> Result<Tensor> {
        let mode = Mode::score(route);
        self.forward_once_images(ids, mode, "a scoring forward pass needs at least one token", Some(images))?
            .into_logits(mode.readout)
    }

    /// The same differentiable batched pass with `steering` added to the
    /// residual stream, so a loss over the logits reaches a steering vector
    /// the plan was built over (`SteeringPlan::from_tensors`).
    pub fn forward_steered_rows(&self, rows: &[&[u32]], steering: &SteeringPlan) -> Result<Tensor> {
        self.forward_rows(
            rows,
            Some(steering),
            None,
            Mode::TRAIN,
            "a training forward pass needs at least one token",
        )?
        .into_logits(Mode::TRAIN.readout)
    }

    /// The same batched pass with no autograd tape, routed through the policy
    /// or the frozen reference exactly as `forward_scored` routes one.
    pub fn forward_scored_rows(&self, rows: &[&[u32]], route: Route) -> Result<Tensor> {
        self.row_logits(
            rows,
            Mode::score(route),
            "a scoring forward pass needs at least one token",
        )
    }

    /// [`Runtime::forward_scored_rows`] with `images` in the pass's cache.
    pub fn forward_scored_image_rows(&self, rows: &[&[u32]], route: Route, images: Images) -> Result<Tensor> {
        let mode = Mode::score(route);
        self.forward_rows(
            rows,
            None,
            Some(images),
            mode,
            "a scoring forward pass needs at least one token",
        )?
        .into_logits(mode.readout)
    }

    /// The batched scoring pass with `steering` added to the residual stream
    /// of the frozen model and no autograd tape: how far a fixed artifact
    /// moves the model's log-probabilities, read without training anything.
    pub fn forward_steered_scored_rows(
        &self,
        rows: &[&[u32]],
        steering: &SteeringPlan,
    ) -> Result<Tensor> {
        let mode = Mode::score(Route::Base);
        self.forward_rows(
            rows,
            Some(steering),
            None,
            mode,
            "a scoring forward pass needs at least one token",
        )?
        .into_logits(mode.readout)
    }

    /// The batched residual stream a reward head reads, `[batch, width,
    /// hidden]`, with no vocabulary projection.
    pub fn forward_hidden_rows(&self, rows: &[&[u32]]) -> Result<Tensor> {
        Ok(self
            .forward_rows(
                rows,
                None,
                None,
                Mode::REWARD,
                "a reward forward pass needs at least one token",
            )?
            .hidden)
    }

    /// [`Runtime::forward_hidden_rows`] with `images` in the pass's cache.
    pub fn forward_hidden_image_rows(&self, rows: &[&[u32]], images: Images) -> Result<Tensor> {
        Ok(self
            .forward_rows(
                rows,
                None,
                Some(images),
                Mode::REWARD,
                "a reward forward pass needs at least one token",
            )?
            .hidden)
    }

    /// The same batched residual stream with no autograd tape, for a reward
    /// model judging several sequences at once (`forward_hidden_scored`'s
    /// pass over many rows).
    pub fn forward_hidden_scored_rows(&self, rows: &[&[u32]]) -> Result<Tensor> {
        Ok(self
            .forward_rows(
                rows,
                None,
                None,
                Mode::JUDGE,
                "a scoring forward pass needs at least one token",
            )?
            .hidden)
    }

    /// [`Runtime::forward_hidden_scored_rows`] with `images` in the pass's
    /// cache: a reward model trained on pairs with images judging
    /// completions after their prompt's images.
    pub fn forward_hidden_scored_image_rows(&self, rows: &[&[u32]], images: Images) -> Result<Tensor> {
        Ok(self
            .forward_rows(
                rows,
                None,
                Some(images),
                Mode::JUDGE,
                "a scoring forward pass needs at least one token",
            )?
            .hidden)
    }

    /// The batched equivalent of `logits`, which must produce logits too.
    fn row_logits(&self, rows: &[&[u32]], mode: Mode, empty: &str) -> Result<Tensor> {
        self.forward_rows(rows, None, None, mode, empty)?.into_logits(mode.readout)
    }

    /// The body every batched forward shares: many right-padded sequences, no
    /// KV cache.
    ///
    /// The cache is off for the reason it is off in `forward_once`, and here
    /// it is also structural: one cache cannot hold rows that end in different
    /// places. Filler is token zero, which is never read — `forward_batch`
    /// masks every padded key out of every real query — and is chosen only
    /// because it is the one id every vocabulary has.
    fn forward_rows(
        &self,
        rows: &[&[u32]],
        steering: Option<&SteeringPlan>,
        images: Option<Images>,
        mode: Mode,
        empty: &str,
    ) -> Result<ForwardOutput> {
        let lengths: Vec<usize> = rows.iter().map(|row| row.len()).collect();
        // Every row is an encode's output, and encoding refuses a text the
        // tokenizer turns into no tokens.
        let Some(width) = lengths
            .iter()
            .copied()
            .max()
            .filter(|_| rows.iter().all(|row| !row.is_empty()))
        else {
            return Err(crate::failures::refuse(
                &crate::failures::model::decoder::ROWS_EMPTY,
                &[("pass", empty), ("lengths", &format!("{lengths:?}"))],
            ));
        };
        let model = self.model.causal(super::WHOLE_SEQUENCE)?;
        let mut flat = Vec::with_capacity(rows.len() * width);
        for row in rows {
            flat.extend_from_slice(row);
            flat.resize(flat.len() + width - row.len(), 0);
        }
        let input = Tensor::from_vec(flat, (rows.len(), width), &self.device)?;
        let mut cache = self.cache(model, false)?;
        if let Some(images) = images {
            cache.set_images(images);
        }
        Ok(model.forward_batch(&input, &lengths, &mut cache, steering, mode)?)
    }

    /// Why this model cannot read packed rows, as `ster.tune.settings`'s
    /// `pack-unfit` names it; `None` when it can.
    pub fn packing_unfit(&self) -> Option<&'static str> {
        match self.model.causal(super::WHOLE_SEQUENCE) {
            Ok(model) => model.packing_unfit(),
            // discarded: a model that does not load reads its parts apart, as the answer says
            Err(_) => Some("its encoder and decoder read the prompt and the answer apart"),
        }
    }

    /// One differentiable forward over `packed`, rows that each lay several
    /// sequences end to end (`packed[row]` the row's sequences, in order),
    /// each attending only within itself: the logits `[1, n, vocab]` of
    /// every sequence, in the order given, each as its own pass would give
    /// them. Every caller checked [`Runtime::packing_unfit`] first.
    pub fn forward_train_packed(&self, packed: &[Vec<&[u32]>]) -> Result<Vec<Tensor>> {
        let model = self.model.causal(super::WHOLE_SEQUENCE)?;
        let segments: Vec<Vec<usize>> = packed.iter().map(|row| row.iter().map(|sequence| sequence.len()).collect()).collect();
        let lengths: Vec<usize> = segments.iter().map(|row| row.iter().sum()).collect();
        let Some(width) = lengths.iter().copied().max().filter(|_| segments.iter().flatten().all(|length| *length > 0)) else {
            return Err(crate::failures::refuse(
                &crate::failures::model::decoder::ROWS_EMPTY,
                &[("pass", "a packed training pass needs sequences of at least one token"), ("lengths", &format!("{segments:?}"))],
            ));
        };
        let mut flat = Vec::with_capacity(packed.len() * width);
        for (row, length) in packed.iter().zip(&lengths) {
            for sequence in row {
                flat.extend_from_slice(sequence);
            }
            flat.resize(flat.len() + width - length, 0);
        }
        let input = Tensor::from_vec(flat, (packed.len(), width), &self.device)?;
        let mut cache = self.cache(model, false)?;
        let logits = model.forward_packed(&input, &segments, &mut cache, Mode::TRAIN)?.into_logits(Mode::TRAIN.readout)?;
        let mut each = Vec::with_capacity(segments.iter().map(Vec::len).sum());
        for (row, lengths) in segments.iter().enumerate() {
            let mut start = 0;
            for &length in lengths {
                each.push(logits.narrow(0, row, 1)?.narrow(1, start, length)?);
                start += length;
            }
        }
        Ok(each)
    }
}
