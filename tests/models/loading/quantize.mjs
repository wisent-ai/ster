#!/usr/bin/env node
// Writes a quantized copy of a product fixture checkpoint, and beside it the
// dense checkpoint holding exactly the weights that quantization stands
// for, so a test can ask the built binary to read one and compare it with
// the other:
//
//   node tests/models/loading/quantize.mjs <fixture dir> <gptq|awq|mxfp4> <quantized dir> <dense dir>
//
// Every projection weight of every layer is quantized in the method's own
// layout (src/runtime/load/quantized/mod.rs documents each); every other tensor
// is copied as it is. Scales are powers of two, which f16 and E8M0 hold
// exactly, so each dense weight scale · (q − zero) is the same f32 whichever
// side computes it. GPTQ is written with a g_idx that groups inputs out of
// order (desc_act), so the unpacking must read it.
import assert from 'node:assert/strict';
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [, , fixture, method, quantizedDir, denseDir] = process.argv;
assert.ok(fixture && quantizedDir && denseDir && ['gptq', 'awq', 'mxfp4'].includes(method),
    'usage: node quantize.mjs <fixture dir> <gptq|awq|mxfp4> <quantized dir> <dense dir>');

// Safetensors: an 8-byte little-endian header length, the JSON header, the
// payload. https://github.com/huggingface/safetensors#format
function readSafetensors(path) {
    const bytes = readFileSync(path);
    const size = Number(bytes.readBigUInt64LE(0));
    const header = JSON.parse(bytes.subarray(8, 8 + size).toString('utf8'));
    const tensors = new Map();
    for (const [name, info] of Object.entries(header)) {
        if (name === '__metadata__') continue;
        const [start, end] = info.data_offsets;
        tensors.set(name, { dtype: info.dtype, shape: info.shape, data: Buffer.from(bytes.subarray(8 + size + start, 8 + size + end)) });
    }
    return tensors;
}

function writeSafetensors(path, tensors) {
    const header = {};
    let offset = 0;
    for (const [name, tensor] of tensors) {
        header[name] = { dtype: tensor.dtype, shape: tensor.shape, data_offsets: [offset, offset + tensor.data.length] };
        offset += tensor.data.length;
    }
    let json = Buffer.from(JSON.stringify(header), 'utf8');
    // The payload starts at a multiple of 8 bytes; the header is padded with spaces.
    const padded = Math.ceil(json.length / 8) * 8;
    json = Buffer.concat([json, Buffer.alloc(padded - json.length, 0x20)]);
    const length = Buffer.alloc(8);
    length.writeBigUInt64LE(BigInt(json.length));
    writeFileSync(path, Buffer.concat([length, json, ...[...tensors.values()].map(tensor => tensor.data)]));
}

const f32 = values => { const data = Buffer.alloc(values.length * 4); values.forEach((v, i) => data.writeFloatLE(v, i * 4)); return data; };
const i32 = values => { const data = Buffer.alloc(values.length * 4); values.forEach((v, i) => data.writeUInt32LE(v >>> 0, i * 4)); return data; };
const u8 = values => Buffer.from(values);
// A power of two 2^e as IEEE binary16: exponent field e + 15, no mantissa.
const f16PowerOfTwo = exponent => { assert.ok(exponent >= -14 && exponent <= 15); return ((exponent + 15) << 10) & 0xffff; };
const f16 = exponents => { const data = Buffer.alloc(exponents.length * 2); exponents.forEach((e, i) => data.writeUInt16LE(f16PowerOfTwo(e), i * 2)); return data; };
const readF32 = tensor => Array.from({ length: tensor.data.length / 4 }, (_, i) => tensor.data.readFloatLE(i * 4));

// The smallest power of two whose `steps` multiples span `largest`.
const exponentFor = (largest, steps) => Math.max(-14, Math.ceil(Math.log2(Math.max(largest, 2 ** -20) / steps)));

const source = readSafetensors(join(fixture, 'model.safetensors'));
const quantized = new Map();
const dense = new Map();
const projections = /\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$/;

for (const [name, tensor] of source) {
    if (!projections.test(name)) {
        quantized.set(name, tensor);
        dense.set(name, tensor);
        continue;
    }
    assert.equal(tensor.dtype, 'F32');
    const [out, inputs] = tensor.shape;
    const weight = readF32(tensor);
    const at = (row, column) => weight[row * inputs + column];
    const prefix = name.slice(0, -'.weight'.length);
    const restored = new Array(out * inputs);
    if (method === 'gptq') {
        // 4 bits, two groups of half the inputs, the inputs dealt to them
        // alternately (desc_act's out-of-order g_idx), zero point 8 stored as 7.
        const groups = 2, zero = 8, per = 8;
        const groupOf = Array.from({ length: inputs }, (_, input) => input % groups);
        const exponents = [];
        for (let g = 0; g < groups; g++) for (let o = 0; o < out; o++) {
            let largest = 0;
            for (let i = 0; i < inputs; i++) if (groupOf[i] === g) largest = Math.max(largest, Math.abs(at(o, i)));
            exponents.push(exponentFor(largest, 7));
        }
        const qweight = new Array((inputs / per) * out).fill(0);
        for (let i = 0; i < inputs; i++) for (let o = 0; o < out; o++) {
            const e = exponents[groupOf[i] * out + o];
            const q = Math.min(15, Math.max(0, Math.round(at(o, i) / 2 ** e) + zero));
            qweight[Math.floor(i / per) * out + o] |= q << (4 * (i % per));
            restored[o * inputs + i] = Math.fround(2 ** e * (q - zero));
        }
        const qzeros = new Array(groups * (out / per)).fill(0);
        for (let g = 0; g < groups; g++) for (let o = 0; o < out; o++) qzeros[g * (out / per) + Math.floor(o / per)] |= (zero - 1) << (4 * (o % per));
        quantized.set(`${prefix}.qweight`, { dtype: 'I32', shape: [inputs / per, out], data: i32(qweight) });
        quantized.set(`${prefix}.qzeros`, { dtype: 'I32', shape: [groups, out / per], data: i32(qzeros) });
        quantized.set(`${prefix}.scales`, { dtype: 'F16', shape: [groups, out], data: f16(exponents) });
        quantized.set(`${prefix}.g_idx`, { dtype: 'I32', shape: [inputs], data: i32(groupOf) });
    } else if (method === 'awq') {
        // 4 bits, groups of 32 consecutive inputs, AWQ's output order.
        const groupSize = 32, zero = 8, order = [0, 2, 4, 6, 1, 3, 5, 7];
        const groups = inputs / groupSize, words = out / 8;
        const exponents = [];
        for (let g = 0; g < groups; g++) for (let o = 0; o < out; o++) {
            let largest = 0;
            for (let i = g * groupSize; i < (g + 1) * groupSize; i++) largest = Math.max(largest, Math.abs(at(o, i)));
            exponents.push(exponentFor(largest, 7));
        }
        const qweight = new Array(inputs * words).fill(0);
        for (let i = 0; i < inputs; i++) for (let w = 0; w < words; w++) for (let k = 0; k < 8; k++) {
            const o = w * 8 + order[k];
            const e = exponents[Math.floor(i / groupSize) * out + o];
            const q = Math.min(15, Math.max(0, Math.round(at(o, i) / 2 ** e) + zero));
            qweight[i * words + w] |= q << (4 * k);
            restored[o * inputs + i] = Math.fround(2 ** e * (q - zero));
        }
        const qzeros = new Array(groups * words).fill(0);
        for (let g = 0; g < groups; g++) for (let w = 0; w < words; w++) for (let k = 0; k < 8; k++) qzeros[g * words + w] |= zero << (4 * k);
        quantized.set(`${prefix}.qweight`, { dtype: 'I32', shape: [inputs, words], data: i32(qweight) });
        quantized.set(`${prefix}.qzeros`, { dtype: 'I32', shape: [groups, words], data: i32(qzeros) });
        quantized.set(`${prefix}.scales`, { dtype: 'F16', shape: [groups, out], data: f16(exponents) });
    } else if (method === 'mxfp4') {
        // E2M1 values and one E8M0 power of two per 32 inputs of a row.
        const values = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
        const groups = inputs / 32;
        const blocks = [], scales = [];
        for (let o = 0; o < out; o++) for (let g = 0; g < groups; g++) {
            let largest = 0;
            for (let i = g * 32; i < (g + 1) * 32; i++) largest = Math.max(largest, Math.abs(at(o, i)));
            const e = Math.max(-126, Math.ceil(Math.log2(Math.max(largest, 2 ** -100) / 6)));
            scales.push(e + 127);
            const codes = [];
            for (let i = g * 32; i < (g + 1) * 32; i++) {
                const scaled = Math.abs(at(o, i)) / 2 ** e;
                let best = 0;
                values.forEach((value, code) => { if (Math.abs(value - scaled) < Math.abs(values[best] - scaled)) best = code; });
                const code = best | (at(o, i) < 0 && best !== 0 ? 8 : 0);
                codes.push(code);
                restored[o * inputs + i] = Math.fround((code & 8 ? -1 : 1) * values[code & 7] * 2 ** e);
            }
            for (let b = 0; b < 16; b++) blocks.push(codes[2 * b] | (codes[2 * b + 1] << 4));
        }
        quantized.set(`${name}_blocks`, { dtype: 'U8', shape: [out, groups, 16], data: u8(blocks) });
        quantized.set(`${name}_scales`, { dtype: 'U8', shape: [out, groups], data: u8(scales) });
    }
    dense.set(name, { dtype: 'F32', shape: [out, inputs], data: f32(restored) });
}

const config = JSON.parse(readFileSync(join(fixture, 'config.json'), 'utf8'));
const quantization = {
    gptq: { quant_method: 'gptq', bits: 4, group_size: -1, desc_act: true, sym: true },
    awq: { quant_method: 'awq', bits: 4, group_size: 32, version: 'gemm', zero_point: true },
    mxfp4: { quant_method: 'mxfp4' },
}[method];
for (const [dir, tensors, stated] of [[quantizedDir, quantized, { ...config, quantization_config: quantization }], [denseDir, dense, config]]) {
    mkdirSync(dir, { recursive: true });
    writeSafetensors(join(dir, 'model.safetensors'), tensors);
    writeFileSync(join(dir, 'config.json'), JSON.stringify(stated, null, 2));
    copyFileSync(join(fixture, 'tokenizer.json'), join(dir, 'tokenizer.json'));
}
