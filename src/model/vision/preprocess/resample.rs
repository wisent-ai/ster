//! Pillow's antialiased resize of 8-bit samples, bit for bit: Pillow's
//! `src/libImaging/Resample.c` (`precompute_coeffs`,
//! `normalize_coeffs_8bpc`, `ImagingResampleHorizontal_8bpc`,
//! `ImagingResampleVertical_8bpc`, `ImagingResampleInner`), which is what
//! Transformers' slow `SiglipImageProcessor` resizes through
//! (`image_transforms.resize`, then `PIL.Image.resize`). A horizontal pass
//! then a vertical one, each rounding back to 8 bits, each skipped when its
//! axis keeps its length.

/// Pillow's `Image.Resampling` numbers, as `preprocessor_config.json`'s
/// `resample` states them (`PIL/Image.py`).
const PILLOW_BILINEAR: usize = 2;
const PILLOW_BICUBIC: usize = 3;
/// Fraction bits of a fixed-point weight: Resample.c's `PRECISION_BITS`,
/// `32 - 8 - 2`, so a sum of 8-bit samples times weights fits 32 bits.
const PRECISION_BITS: u32 = 22;
/// The cubic's `a` in Resample.c's `bicubic_filter`.
const BICUBIC_A: f64 = -0.5;
/// The kernels' radii in input samples before downscaling widens them:
/// Resample.c's `BILINEAR` and `BICUBIC` `support`.
const BILINEAR_SUPPORT: f64 = 1.0;
const BICUBIC_SUPPORT: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Filter {
    Bilinear,
    Bicubic,
}

impl Filter {
    /// The filter Pillow numbers `number`, of the two Ster implements.
    pub fn from_pillow(number: usize) -> Option<Self> {
        match number {
            PILLOW_BILINEAR => Some(Self::Bilinear),
            PILLOW_BICUBIC => Some(Self::Bicubic),
            _ => None,
        }
    }

    fn support(self) -> f64 {
        match self {
            Self::Bilinear => BILINEAR_SUPPORT,
            Self::Bicubic => BICUBIC_SUPPORT,
        }
    }

    /// Resample.c's `bilinear_filter` and `bicubic_filter`.
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        let one = BILINEAR_SUPPORT;
        match self {
            Self::Bilinear if x < one => one - x,
            Self::Bilinear => 0.0,
            Self::Bicubic => {
                let a = BICUBIC_A;
                if x < one {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + one
                } else if x < BICUBIC_SUPPORT {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
        }
    }
}

/// One output sample's inputs: the first input index and the fixed-point
/// weight of each input from there on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Taps {
    pub start: usize,
    pub weights: Vec<i64>,
}

/// `precompute_coeffs` then `normalize_coeffs_8bpc` for an axis of `input`
/// samples resized to `output`.
pub(crate) fn taps(input: usize, output: usize, filter: Filter) -> Vec<Taps> {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let reciprocal = 1.0 / filterscale;
    let unit = f64::from(1u32 << PRECISION_BITS);
    (0..output)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            // C's `(int)` truncates toward zero, as `as` does.
            let start = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let raw: Vec<f64> = (start..end)
                .map(|at| filter.weight((at as f64 - center + 0.5) * reciprocal))
                .collect();
            let total: f64 = raw.iter().sum();
            let weights = raw
                .into_iter()
                .map(|weight| if total != 0.0 { weight / total } else { weight })
                .map(|weight| {
                    let scaled = weight * unit;
                    if weight < 0.0 {
                        (scaled - 0.5) as i64
                    } else {
                        (scaled + 0.5) as i64
                    }
                })
                .collect();
            Taps { start, weights }
        })
        .collect()
}

/// Resample.c's `clip8`: a fixed-point sum back to one 8-bit sample.
fn clip8(sum: i64) -> u8 {
    if sum >= 1i64 << (PRECISION_BITS + u8::BITS) {
        u8::MAX
    } else if sum <= 0 {
        0
    } else {
        (sum >> PRECISION_BITS) as u8
    }
}

/// One output sample from `samples`, the input samples the taps start at,
/// `stride` apart.
fn sample(samples: &[u8], stride: usize, taps: &Taps) -> u8 {
    let mut sum = 1i64 << (PRECISION_BITS - 1);
    for (offset, weight) in taps.weights.iter().enumerate() {
        sum += i64::from(samples[(taps.start + offset) * stride]) * weight;
    }
    clip8(sum)
}

/// Interleaved 8-bit pixels, `channels` per pixel, `width × height`,
/// resized to `columns × rows` as `Image.resize((columns, rows), filter)`
/// resizes them.
pub(crate) fn resize(
    pixels: &[u8],
    (width, height): (usize, usize),
    channels: usize,
    (columns, rows): (usize, usize),
    filter: Filter,
) -> Vec<u8> {
    let mut data = pixels.to_vec();
    if columns != width {
        let row_taps = taps(width, columns, filter);
        let mut out = Vec::with_capacity(columns * height * channels);
        for row in 0..height {
            let line = &data[row * width * channels..(row + 1) * width * channels];
            for tap in &row_taps {
                for channel in 0..channels {
                    out.push(sample(&line[channel..], channels, tap));
                }
            }
        }
        data = out;
    }
    if rows != height {
        let column_taps = taps(height, rows, filter);
        let stride = columns * channels;
        let mut out = Vec::with_capacity(rows * stride);
        for tap in &column_taps {
            for at in 0..stride {
                out.push(sample(&data[at..], stride, tap));
            }
        }
        data = out;
    }
    data
}
