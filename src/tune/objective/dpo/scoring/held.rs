//! The held-out pairs scored as a training step scores them, through the
//! weights the last step left.

use super::*;

/// The mean preference loss of the held-out pairs `encoded`, their images
/// `pixels`, through the weights the last step left, read `batch` pairs a
/// pass as training reads them and scored as a training step scores them.
pub(in super::super) fn held_out(
    runtime: &Runtime,
    encoded: &[Scored],
    pixels: &[Vec<Tensor>],
    batch: usize,
    preference: Preference,
) -> Result<f64> {
    let mut total = 0f64;
    let slots: Vec<usize> = (0..encoded.len()).collect();
    for forward in slots.chunks(batch) {
        let rows: Vec<&[u32]> = forward
            .iter()
            .flat_map(|&slot| [encoded[slot].pair.chosen.as_slice(), encoded[slot].pair.rejected.as_slice()])
            .collect();
        let sides = rows.len() / forward.len();
        let read = batch::read_rows_at(&rows, batch, sides, |start, pass| {
            let held = batch::row_images(pixels, forward, sides, start, pass.len());
            if held.is_empty() {
                runtime.forward_train_rows(pass)
            } else {
                let images = runtime.image_features(&held)?;
                runtime.forward_train_image_rows(pass, images)
            }
        })?;
        for (pair_rows, &slot) in read.chunks_exact(sides).zip(forward) {
            let [chosen, rejected] = pair_rows else {
                unreachable!("every pair is read as its two sides");
            };
            total += step_loss(runtime, &encoded[slot], chosen, rejected, preference)?.loss;
        }
    }
    Ok(total / encoded.len() as f64)
}
