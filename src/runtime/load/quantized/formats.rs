//! The packed formats a quantized checkpoint's weights are unpacked from:
//! GPTQ, AWQ and MXFP4, each read back to dense floats.

use super::*;

impl Dequantizing {
    pub(super) fn gptq(
        &self,
        name: &str,
        prefix: &str,
        bits: u32,
        group_size: Option<usize>,
        zero_offset: bool,
        device: &Device,
    ) -> tensory::Result<Tensor> {
        let per = (32 / bits) as usize;
        let mask = (1u32 << bits) - 1;
        let qweight = format!("{prefix}.qweight");
        let (packed_shape, packed) = self.words(name, &qweight, 2)?;
        let (rows, out) = (packed_shape[0], packed_shape[1]);
        let inputs = rows * per;
        let qzeros = format!("{prefix}.qzeros");
        let (zero_shape, zeros) = self.words(name, &qzeros, 2)?;
        let (scale_shape, scales) = self.floats(name, &format!("{prefix}.scales"))?;
        // fallback: a scale of no shape has no groups
        let groups = scale_shape.first().copied().unwrap_or_default();
        let zero_words = out.div_ceil(per);
        if scale_shape != [groups, out] || zero_shape != [groups, zero_words] {
            return Err(self.misfit(
                name,
                &qzeros,
                format!("{zero_shape:?} beside scales {scale_shape:?}"),
                format!("[{groups}, {zero_words}] beside scales [{groups}, {out}]"),
            ));
        }
        let g_idx_name = format!("{prefix}.g_idx");
        let group_of: Vec<usize> = if self.has(&g_idx_name) {
            let (shape, indices) = self.words(name, &g_idx_name, 1)?;
            if shape != [inputs] {
                return Err(self.misfit(name, &g_idx_name, format!("{shape:?}"), format!("[{inputs}]")));
            }
            indices.into_iter().map(|index| index as usize).collect()
        } else {
            // fallback: no group size groups every input as one
            let size = group_size.unwrap_or(inputs);
            (0..inputs).map(|input| input / size).collect()
        };
        if let Some(bad) = group_of.iter().find(|&&group| group >= groups) {
            return Err(self.misfit(name, &g_idx_name, format!("a group {bad}"), format!("groups below {groups}")));
        }
        let offset = u32::from(zero_offset);
        let mut dense = vec![0f32; out * inputs];
        for (input, &group) in group_of.iter().enumerate() {
            let word_row = input / per;
            let shift = bits * (input % per) as u32;
            for column in 0..out {
                let q = (packed[word_row * out + column] >> shift) & mask;
                let zero_word = zeros[group * zero_words + column / per];
                let zero = ((zero_word >> (bits * (column % per) as u32)) & mask) + offset;
                let scale = scales[group * out + column];
                dense[column * inputs + input] = scale * (q as f32 - zero as f32);
            }
        }
        Tensor::from_vec(dense, (out, inputs), device)
    }

    pub(super) fn awq(&self, name: &str, prefix: &str, group_size: usize, device: &Device) -> tensory::Result<Tensor> {
        // Nibble k of a word holds output 8·c + ORDER[k].
        const ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let qweight = format!("{prefix}.qweight");
        let (packed_shape, packed) = self.words(name, &qweight, 2)?;
        let (inputs, words) = (packed_shape[0], packed_shape[1]);
        let out = words * 8;
        let qzeros = format!("{prefix}.qzeros");
        let (zero_shape, zeros) = self.words(name, &qzeros, 2)?;
        let (scale_shape, scales) = self.floats(name, &format!("{prefix}.scales"))?;
        let groups = inputs.div_ceil(group_size);
        if scale_shape != [groups, out] || zero_shape != [groups, words] {
            return Err(self.misfit(
                name,
                &qzeros,
                format!("{zero_shape:?} beside scales {scale_shape:?}"),
                format!("[{groups}, {words}] beside scales [{groups}, {out}]"),
            ));
        }
        let mut dense = vec![0f32; out * inputs];
        for input in 0..inputs {
            let group = input / group_size;
            for word in 0..words {
                let packed_word = packed[input * words + word];
                let zero_word = zeros[group * words + word];
                for (nibble, &place) in ORDER.iter().enumerate() {
                    let column = word * 8 + place;
                    let shift = 4 * nibble as u32;
                    let q = (packed_word >> shift) & 0xF;
                    let zero = (zero_word >> shift) & 0xF;
                    let scale = scales[group * out + column];
                    dense[column * inputs + input] = scale * (q as f32 - zero as f32);
                }
            }
        }
        Tensor::from_vec(dense, (out, inputs), device)
    }

    pub(super) fn mxfp4(&self, name: &str, device: &Device) -> tensory::Result<Tensor> {
        // E2M1: sign, two exponent bits, one mantissa bit.
        const VALUES: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let blocks_name = format!("{name}_blocks");
        let scales_name = format!("{name}_scales");
        let (block_type, block_shape, blocks) = self.raw(&blocks_name)?;
        let (scale_type, scale_shape, scales) = self.raw(&scales_name)?;
        let rank = block_shape.len();
        if block_type != "U8" || rank < 2 || block_shape[rank - 1] != 16 {
            return Err(self.misfit(name, &blocks_name, format!("{block_type} {block_shape:?}"), "u8 blocks of 16 bytes".to_owned()));
        }
        if scale_type != "U8" || scale_shape.as_slice() != &block_shape[..rank - 1] {
            return Err(self.misfit(
                name,
                &scales_name,
                format!("{scale_type} {scale_shape:?}"),
                format!("u8 {:?}", &block_shape[..rank - 1]),
            ));
        }
        let mut dense = Vec::with_capacity(blocks.len() * 2);
        for (block, &exponent) in blocks.chunks_exact(16).zip(scales) {
            let scale = 2f32.powi(i32::from(exponent) - 127);
            for &byte in block {
                dense.push(VALUES[(byte & 0x0F) as usize] * scale);
                dense.push(VALUES[(byte >> 4) as usize] * scale);
            }
        }
        // [..., rows, groups, 16] bytes are [..., rows, groups · 32] values.
        let mut shape: Vec<usize> = block_shape[..rank - 2].to_vec();
        shape.push(block_shape[rank - 2] * 32);
        let tensor = Tensor::from_vec(dense, shape.as_slice(), device)?;
        let dims = tensor.rank();
        if dims < 3 {
            return Ok(tensor);
        }
        tensor.transpose(dims - 2, dims - 1)?.contiguous()
    }
}
