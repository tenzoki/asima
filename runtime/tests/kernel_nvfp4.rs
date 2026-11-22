//! The `nvfp4` quantiser against its CPU reference, bit for bit: every code
//! word, every scale byte and the global scale of the kernel's output equal
//! `asirl::gpu::reference::nvfp4_quantize`'s, and the amax kernel equals
//! `reference::nvfp4_amax`. Each case prints its differing bytes, which must
//! be zero. Needs a GPU of the Apple8 family or later; the tests that are not
//! ignored need no model.
//!
//! The synthetic matrices reach every case of the function (plan step 24):
//! an all-zero block, blocks at both clamp bounds of the recast, elements on
//! each fp4 rounding bound, candidates of exactly equal error, a recast at
//! an exact e4m3 midpoint (the 8/7 ratio of layer 30's `in_proj_qkv`,
//! analysis `261115-1928-…`, finding 2), and equal sweep and export amaxes.
//! Each case also asserts on the CPU reference that its matrix reaches what
//! it is named for, so that a case cannot pass by missing its subject.
//!
//! The ignored test runs the kernel over five tensor kinds of three layers
//! of the 9B model, `models/qwen3.5-9b` (or `$ASIRL_MODELS/qwen3.5-9b`),
//! each tensor wrapped without a copy as the page-aligned range of its shard,
//! as the cache build wraps it, and compares sampled rows with the CPU
//! reference; it reports the kernel's time per tensor and projected per 9B
//! build:
//!
//!     cargo test --offline --release --test kernel_nvfp4 -- --ignored --nocapture

#![allow(clippy::float_cmp, reason = "every value compared is exact: the comparison is the test")]
#![allow(clippy::manual_midpoint, reason = "the midpoints are computed as the kernel computes them")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use asirl::gpu::reference::{
    self, E4M3_LARGEST, E4M3_LARGEST_CODE, E4M3_SMALLEST, FP4_BOUNDS, bf16_to_f32, e4m3_value, f32_to_bf16,
};
use asirl::gpu::routines::Operand;
use asirl::gpu::routines::nvfp4::{self, Nvfp4, Nvfp4Amaxes, Nvfp4Shape, Nvfp4Tensor};
use asirl::gpu::{Buffer, Device, Library, page_size};
use asirl::weights::mmap::MappedFile;
use asirl::weights::safetensors::{Dtype, Header, Index};

fn device() -> Device {
    Device::open().expect("a Metal device of the Apple8 family or later")
}

fn library(device: &Device) -> Library {
    nvfp4::compile(device).expect("the nvfp4 source compiles with safe math")
}

/// A deterministic generator (splitmix64), so every run sees the same matrices.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Roughly normal, mean 0 and deviation 1: the sum of four uniforms.
    fn normal(&mut self) -> f32 {
        ((0..4).map(|_| self.unit()).sum::<f32>() - 2.0) * 3f32.sqrt()
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

fn upload(device: &Device, weight: &[u16]) -> Buffer {
    let mut buffer = device.new_buffer(weight.len() * 2).expect("a weight buffer");
    // SAFETY: the buffer is new and in no pass.
    let bytes = unsafe { buffer.bytes_mut() };
    for (chunk, value) in bytes.chunks_exact_mut(2).zip(weight) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    buffer
}

/// The bytes in which two quantisations differ: code words, scale bytes and
/// the global scale's four bytes.
fn differing_bytes(gpu: &Nvfp4Tensor, cpu: &Nvfp4Tensor) -> usize {
    assert_eq!(gpu.codes.len(), cpu.codes.len(), "the code words");
    assert_eq!(gpu.scales.len(), cpu.scales.len(), "the scale bytes");
    let codes: usize = gpu
        .codes
        .iter()
        .zip(&cpu.codes)
        .map(|(a, b)| a.to_le_bytes().iter().zip(b.to_le_bytes()).filter(|(x, y)| **x != *y).count())
        .sum();
    let scales = gpu.scales.iter().zip(&cpu.scales).filter(|(a, b)| a != b).count();
    let global =
        gpu.global_scale.to_le_bytes().iter().zip(cpu.global_scale.to_le_bytes()).filter(|(a, b)| **a != *b).count();
    codes + scales + global
}

/// Quantises `weight` on the GPU and on the CPU and asserts that no byte
/// differs; returns the CPU's result.
fn check(
    device: &Device,
    kernel: &Nvfp4<'_>,
    name: &str,
    shape: Nvfp4Shape,
    weight: &[u16],
    amaxes: Nvfp4Amaxes,
) -> Nvfp4Tensor {
    let buffer = upload(device, weight);
    let (gpu, seconds) = kernel.quantize(device, &shape, Operand::whole(&buffer), amaxes).expect("the kernel runs");
    let cpu = reference::nvfp4_quantize(&shape, weight, amaxes);
    let differing = differing_bytes(&gpu, &cpu);
    println!(
        "{name}: {} × {}, sweep {:e} export {:e}, {} blocks, {differing} differing bytes, GPU {:.3} ms",
        shape.rows,
        shape.columns,
        amaxes.sweep,
        amaxes.export,
        shape.blocks(),
        seconds * 1e3
    );
    assert_eq!(differing, 0, "{name}: the kernel and the CPU reference differ in {differing} bytes");
    cpu
}

/// The blocks of a bf16 matrix as float32.
fn blocks(weight: &[u16]) -> Vec<[f32; 16]> {
    weight
        .chunks_exact(16)
        .map(|chunk| {
            let mut block = [0.0f32; 16];
            for (value, &bits) in block.iter_mut().zip(chunk) {
                *value = bf16_to_f32(bits);
            }
            block
        })
        .collect()
}

fn bf16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&value| f32_to_bf16(value)).collect()
}

/// A bf16 value that is exactly `value`; the constructions below rely on it.
fn exact_bf16(value: f32) -> u16 {
    let bits = f32_to_bf16(value);
    assert_eq!(bf16_to_f32(bits).to_bits(), value.to_bits(), "{value} is a bf16 value");
    bits
}

/// An amax whose global scale is exactly 2^-k: then every block scale
/// e4m3(c) · gs has at most four significant bits and the bf16 elements below
/// can be placed exactly on a scale's multiples.
fn amax_of_power_of_two_scale(k: i32) -> f32 {
    let amax = 2688.0 * 2f32.powi(-k);
    assert_eq!(nvfp4::global_scale(amax), 2f32.powi(-k), "2688 · 2^-{k} · float32(1/2688) is 2^-{k}");
    amax
}

fn random_matrix(random: &mut Random, elements: usize, deviation: f32) -> Vec<u16> {
    (0..elements).map(|_| f32_to_bf16(random.normal() * deviation)).collect()
}

#[test]
fn the_amax_kernel_is_the_largest_magnitude() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let mut random = Random(1);
    for (elements, deviation) in [(1usize, 0.5f32), (255, 0.02), (257, 3.0), (65_536, 0.02), (1_000_003, 0.01)] {
        let mut weight = random_matrix(&mut random, elements, deviation);
        // The largest magnitude is a negative element in the middle.
        let at = elements / 2;
        weight[at] = f32_to_bf16(-(deviation * 40.0));
        let buffer = upload(&device, &weight);
        let gpu = kernel.amax(&device, Operand::whole(&buffer), elements as u64).expect("the amax kernel runs");
        let cpu = reference::nvfp4_amax(&weight);
        println!("amax of {elements} elements: GPU {gpu:e}, CPU {cpu:e}");
        assert_eq!(gpu.to_bits(), cpu.to_bits(), "{elements} elements");
        assert_eq!(cpu, bf16_to_f32(weight[at]).abs());
    }
    let weight = [f32_to_bf16(1.0), 0x7fc0, f32_to_bf16(-2.0)];
    let buffer = upload(&device, &weight);
    let error = kernel.amax(&device, Operand::whole(&buffer), 3).expect_err("a NaN is refused");
    assert!(error.to_string().contains("NaN"), "{error}");
    assert!(reference::nvfp4_amax(&weight).is_nan(), "the reference carries the NaN");
}

#[test]
fn random_matrices_at_their_own_amax() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let mut random = Random(2);
    for (rows, columns, deviation) in
        [(1u32, 16u32, 1.0f32), (3, 48, 0.02), (17, 784, 0.05), (64, 4096, 0.02), (256, 1024, 7.0)]
    {
        let shape = Nvfp4Shape { rows, columns };
        let weight = random_matrix(&mut random, shape.elements(), deviation);
        let amax = reference::nvfp4_amax(&weight);
        check(&device, &kernel, "random", shape, &weight, Nvfp4Amaxes::own(amax));
    }
}

#[test]
fn equal_sweep_and_export_amaxes_keep_the_searched_scale() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let mut random = Random(3);
    let shape = Nvfp4Shape { rows: 96, columns: 512 };
    // Each block of its own magnitude, so the searched scales span the codes.
    let mut weight = Vec::with_capacity(shape.elements());
    for _ in 0..shape.blocks() {
        let magnitude = 2f32.powf(random.unit() * 14.0 - 12.0);
        weight.extend((0..16).map(|_| f32_to_bf16(random.normal() * magnitude)));
    }
    let amaxes = Nvfp4Amaxes::own(reference::nvfp4_amax(&weight));
    let cpu = check(&device, &kernel, "equal amaxes", shape, &weight, amaxes);
    let sweep_scale = nvfp4::global_scale(amaxes.sweep);
    let mut codes = std::collections::BTreeSet::new();
    for (block, &scale) in blocks(&weight).iter().zip(&cpu.scales) {
        let searched = reference::nvfp4_search(block, sweep_scale);
        assert_eq!(scale, searched, "the recast at equal amaxes returns the searched scale");
        codes.insert(searched);
    }
    println!("equal amaxes: {} distinct scale codes", codes.len());
    assert!(codes.len() > 60, "the blocks reach many scales");
}

#[test]
fn a_zero_block_and_both_clamp_bounds_of_the_recast() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let amax = 0.328_125f32;
    let gs = nvfp4::global_scale(amax);
    let mut random = Random(4);
    // Block 0: zeros. Block 1: sixteen times ±amax, which only the largest
    // scale represents without error. Block 2: elements below a quarter of
    // the smallest block scale, which every scale rounds to zero, so that
    // every code ties. Blocks 3 to 7: random at the tensor's magnitude.
    let mut values = vec![0.0f32; 16];
    values.extend((0..16).map(|i| if i % 3 == 0 { -amax } else { amax }));
    values.extend((0..16).map(|i| (i as f32 - 8.0) * 0.01 * E4M3_SMALLEST * gs));
    values.extend((0..80).map(|_| random.normal() * amax / 4.0));
    let weight = bf16(&values);
    let shape = Nvfp4Shape { rows: 2, columns: 64 };
    let all = blocks(&weight);
    assert_eq!(reference::nvfp4_search(&all[0], gs), 1, "the zero block ties at every code and takes the lowest");
    assert_eq!(reference::nvfp4_search(&all[1], gs), E4M3_LARGEST_CODE, "the amax block takes 448");
    assert_eq!(reference::nvfp4_search(&all[2], gs), 1, "the tiny block ties at every code and takes 2^-9");
    for (name, amaxes) in [
        ("equal amaxes", Nvfp4Amaxes::own(amax)),
        // A sweep below the export: the recast shrinks, the smallest scale clamps at 2^-9.
        ("sweep 7/8 of export", Nvfp4Amaxes { sweep: amax, export: amax * 8.0 / 7.0 }),
        // A sweep above the export: the recast grows, the largest clamps at 448.
        ("sweep 8/7 of export", Nvfp4Amaxes { sweep: amax, export: amax * 7.0 / 8.0 }),
    ] {
        let cpu = check(&device, &kernel, name, shape, &weight, amaxes);
        assert_eq!(cpu.codes[..2], [0, 0], "{name}: the zero block's codes are zero");
        if amaxes.sweep < amaxes.export {
            assert_eq!(reference::nvfp4_recast(1, amaxes), E4M3_SMALLEST, "{name}: clamped at 2^-9");
            assert!(e4m3_value(1) * amaxes.sweep / amaxes.export < E4M3_SMALLEST);
            assert_eq!(cpu.scales[0], 1);
        }
        if amaxes.sweep > amaxes.export {
            assert_eq!(reference::nvfp4_recast(E4M3_LARGEST_CODE, amaxes), E4M3_LARGEST, "{name}: clamped at 448");
            assert!(E4M3_LARGEST * amaxes.sweep / amaxes.export > E4M3_LARGEST);
            assert_eq!(cpu.scales[1], E4M3_LARGEST_CODE);
        }
    }
}

#[test]
fn elements_on_every_fp4_rounding_bound() {
    // Per target scale and bound, a block of one ±bound · u among fifteen
    // fillers on the fp4 grid at u = e4m3(target) · gs, so that at the target
    // the bound element alone has an error. The first filler pattern under
    // which the search keeps the target is taken: a filler of ±6 alone is
    // also exact at 1.5, 2 and 3 times the target (as 4, 3 and 2), and the
    // patterns with ±4 and ±0.5 make those scales cost more.
    const FILLERS: [[f32; 15]; 3] = [
        [6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0],
        [6.0, -6.0, 4.0, -4.0, 4.0, -4.0, 0.5, -0.5, 0.5, -0.5, 6.0, -6.0, 4.0, -4.0, 6.0],
        [6.0, -6.0, 4.0, -4.0, 1.5, -1.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 4.0, -4.0, 1.0],
    ];
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let k = 12;
    let amax = amax_of_power_of_two_scale(k);
    let gs = 2f32.powi(-k);
    let targets = [0x30u8, 0x38, 0x3b, 0x3d, 0x3f, 0x45, 0x52];
    let mut values = Vec::new();
    let mut expected = Vec::new();
    for &target in &targets {
        let unit = e4m3_value(target) * gs;
        for &(bound, _) in &FP4_BOUNDS {
            for sign in [1.0f32, -1.0] {
                let block = FILLERS
                    .iter()
                    .map(|filler| {
                        let mut block = [0.0f32; 16];
                        block[5] = sign * bound * unit;
                        for (slot, &value) in (0..16).filter(|&i| i != 5).zip(filler) {
                            block[slot] = value * unit;
                        }
                        block
                    })
                    .find(|block| reference::nvfp4_search(block, gs) == target)
                    .unwrap_or_else(|| panic!("a filler keeps the target {target:#04x} for the bound {bound}"));
                values.extend_from_slice(&block);
                expected.push((target, sign * bound));
            }
        }
    }
    let weight: Vec<u16> = values.iter().map(|&value| exact_bf16(value)).collect();
    let shape = Nvfp4Shape { rows: targets.len() as u32, columns: (values.len() / targets.len()) as u32 };
    let cpu = check(&device, &kernel, "fp4 bounds", shape, &weight, Nvfp4Amaxes::own(amax));
    for ((block, &scale), &(target, scaled)) in blocks(&weight).iter().zip(&cpu.scales).zip(&expected) {
        assert_eq!(scale, target, "the block of bound {scaled} keeps its target scale");
        assert_eq!((block[5] / (e4m3_value(scale) * gs)).to_bits(), scaled.to_bits(), "the element lies on the bound");
    }
}

#[test]
fn candidates_of_exactly_equal_error_take_the_lowest_code() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let k = 10;
    let amax = amax_of_power_of_two_scale(k);
    let gs = 2f32.powi(-k);
    let errors = |block: &[f32; 16]| -> Vec<f32> {
        (1..=E4M3_LARGEST_CODE).map(|code| reference::nvfp4_block_error(block, e4m3_value(code) * gs)).collect()
    };
    let minimum_ties = |block: &[f32; 16]| -> (f32, usize) {
        let errors = errors(block);
        let least = errors.iter().copied().fold(f32::INFINITY, f32::min);
        (least, errors.iter().filter(|&&error| error == least).count())
    };
    // Zero-error ties: one element 6 · e4m3(c) · gs is exact at c, 2c, 1.5c, 3c, …
    let mut chosen: Vec<[f32; 16]> = Vec::new();
    for target in [0x20u8, 0x38, 0x41] {
        let mut block = [0.0f32; 16];
        block[3] = 6.0 * e4m3_value(target) * gs;
        let (least, ties) = minimum_ties(&block);
        assert!(least == 0.0 && ties > 1, "a zero-error tie at {target:#04x}");
        assert_eq!(reference::nvfp4_search(&block, gs), target, "the lowest of the tied codes");
        chosen.push(block);
    }
    // Ties at a positive error, found among blocks of small multiples of a
    // power of two, whose errors are exact sums.
    let mut random = Random(5);
    let mut positive = 0;
    for _ in 0..200_000 {
        let step = 2f32.powi(-(random.below(6) as i32) - 4);
        let mut block = [0.0f32; 16];
        for value in &mut block {
            *value = (random.below(25) as f32 - 12.0) * step;
        }
        let (least, ties) = minimum_ties(&block);
        if least > 0.0 && ties > 1 {
            chosen.push(block);
            positive += 1;
            if positive == 61 {
                break;
            }
        }
    }
    println!("ties: {} zero-error blocks, {positive} blocks tied at a positive error", 3);
    assert!(positive > 0, "a block tied at a positive error was found");
    let values: Vec<f32> = chosen.iter().flatten().copied().collect();
    let weight: Vec<u16> = values.iter().map(|&value| exact_bf16(value)).collect();
    let shape = Nvfp4Shape { rows: chosen.len() as u32, columns: 16 };
    check(&device, &kernel, "equal errors", shape, &weight, Nvfp4Amaxes::own(amax));
}

#[test]
fn a_recast_on_an_exact_e4m3_midpoint_rounds_up() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    // Layer 30's in_proj_qkv of the 9B: its own amax 0.328125, the pair's 0.375.
    let amaxes = Nvfp4Amaxes { sweep: 0.328_125, export: 0.375 };
    let mut random = Random(6);
    let shape = Nvfp4Shape { rows: 128, columns: 512 };
    let mut weight = Vec::with_capacity(shape.elements());
    for _ in 0..shape.blocks() {
        let magnitude = amaxes.sweep * 2f32.powf(-random.unit() * 10.0) / 3.0;
        weight.extend((0..16).map(|_| f32_to_bf16((random.normal() * magnitude).clamp(-amaxes.sweep, amaxes.sweep))));
    }
    let cpu = check(&device, &kernel, "midpoint recast", shape, &weight, amaxes);
    let sweep_scale = nvfp4::global_scale(amaxes.sweep);
    let midpoints: Vec<f32> = (0..E4M3_LARGEST_CODE).map(|k| (e4m3_value(k) + e4m3_value(k + 1)) / 2.0).collect();
    let mut on_midpoint = 0;
    for (block, &scale) in blocks(&weight).iter().zip(&cpu.scales) {
        let recast = reference::nvfp4_recast(reference::nvfp4_search(block, sweep_scale), amaxes);
        if let Some(k) = midpoints.iter().position(|&midpoint| midpoint == recast) {
            assert_eq!(scale as usize, k + 1, "the midpoint {recast} takes the upper code");
            on_midpoint += 1;
        }
    }
    println!("midpoint recast: {on_midpoint} of {} blocks recast onto an exact midpoint", shape.blocks());
    assert!(on_midpoint > 0, "some block's recast lies on an exact midpoint");
    assert_eq!(reference::nvfp4_recast(0x64, amaxes), 42.0, "48 · 7/8 is 42, between 40 and 44");
}

#[test]
fn a_tensor_in_page_aligned_memory_at_an_offset() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let mut random = Random(7);
    let shape = Nvfp4Shape { rows: 40, columns: 256 };
    let weight = random_matrix(&mut random, shape.elements(), 0.03);
    // The tensor starts 6 bytes into a page-aligned allocation of whole pages,
    // as a tensor starts inside the wrapped range of its shard.
    let offset = 6;
    let page = page_size();
    let length = (offset + weight.len() * 2).div_ceil(page) * page;
    let layout = std::alloc::Layout::from_size_align(length, page).expect("a page layout");
    // SAFETY: a non-zero size; freed below after the buffer is dropped.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!memory.is_null());
    // SAFETY: the allocation holds `length` bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(memory, length) };
    for (chunk, value) in bytes[offset..].chunks_exact_mut(2).zip(&weight) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    {
        // SAFETY: page aligned, whole pages, alive until after the buffer drops;
        // the kernels only read it.
        let buffer = unsafe { device.wrap_buffer(memory, length) }.expect("the memory is wrapped");
        let operand = Operand { buffer: &buffer, offset };
        let amax = kernel.amax(&device, operand, shape.elements() as u64).expect("the amax kernel runs");
        assert_eq!(amax.to_bits(), reference::nvfp4_amax(&weight).to_bits());
        let amaxes = Nvfp4Amaxes::own(amax);
        let (gpu, _) = kernel.quantize(&device, &shape, operand, amaxes).expect("the kernel runs");
        let differing = differing_bytes(&gpu, &reference::nvfp4_quantize(&shape, &weight, amaxes));
        println!("page-aligned at offset {offset}: {differing} differing bytes");
        assert_eq!(differing, 0);
        let odd = Operand { buffer: &buffer, offset: 7 };
        assert!(kernel.quantize(&device, &shape, odd, amaxes).is_err(), "an odd offset is refused");
    }
    // SAFETY: allocated above with this layout; the buffer is dropped.
    unsafe { std::alloc::dealloc(memory, layout) };
}

#[test]
fn the_routine_refuses_what_it_cannot_quantise() {
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let buffer = upload(&device, &[0u16; 64]);
    let operand = Operand::whole(&buffer);
    let shape = Nvfp4Shape { rows: 2, columns: 32 };
    assert!(kernel.quantize(&device, &shape, operand, Nvfp4Amaxes::own(0.0)).is_err(), "an all-zero tensor");
    assert!(kernel.quantize(&device, &Nvfp4Shape { rows: 2, columns: 24 }, operand, Nvfp4Amaxes::own(1.0)).is_err());
    assert!(
        kernel.quantize(&device, &Nvfp4Shape { rows: 3, columns: 32 }, operand, Nvfp4Amaxes::own(1.0)).is_err(),
        "past the buffer"
    );
    assert!(kernel.amax(&device, operand, 0).is_err(), "an empty tensor");
}

// --- The 9B model -------------------------------------------------------------

const MODEL: &str = "qwen3.5-9b";
const LAYERS: [usize; 3] = [0, 14, 30];
const SAMPLED_ROWS: usize = 192;

/// The 9B's nvfp4 tensor kinds the test runs, by the last two parts of the
/// module path, with the number of such tensors in the 9B (32 layers, 24 of
/// them linear attention), for the projection. `out_proj` is timed for the
/// projection and compared as well.
const KINDS: [(&str, usize); 6] = [
    ("mlp.gate_proj", 32),
    ("mlp.up_proj", 32),
    ("mlp.down_proj", 32),
    ("linear_attn.in_proj_qkv", 24),
    ("linear_attn.in_proj_z", 24),
    ("linear_attn.out_proj", 24),
];

fn model_dir() -> PathBuf {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate lies in the workspace");
    let root = std::env::var_os("ASIRL_MODELS").map_or_else(|| workspace.join("models"), |root| workspace.join(root));
    root.join(MODEL)
}

/// The 9B's shards, mapped, with their headers, and where each tensor lies.
struct Shards {
    files: Vec<(MappedFile, Header)>,
    map: BTreeMap<String, usize>,
}

impl Shards {
    fn open(dir: &Path) -> Shards {
        let index = Index::read(&dir.join("model.safetensors.index.json")).expect("the 9B's index");
        let files = index
            .shards()
            .iter()
            .map(|name| {
                let file = MappedFile::open(&dir.join(name)).expect("a shard maps");
                let header = Header::parse(file.bytes()).expect("a shard's header");
                (file, header)
            })
            .collect();
        let map = index.weight_map().iter().cloned().collect();
        Shards { files, map }
    }

    /// The shard, its header's tensor entry and the tensor's absolute byte range.
    fn locate(&self, name: &str) -> (&MappedFile, usize, usize, Vec<usize>) {
        let shard = *self.map.get(name).unwrap_or_else(|| panic!("{name} is in the index"));
        let (file, header) = &self.files[shard];
        let info = header.tensor(name).unwrap_or_else(|| panic!("{name} is in its shard"));
        assert_eq!(info.dtype, Dtype::BF16, "{name} is bf16");
        (file, header.data_start() + info.begin, header.data_start() + info.end, info.shape.clone())
    }
}

/// One tensor's page-aligned range wrapped as a GPU buffer, and the offset
/// of its first byte inside the range.
fn wrap_range(device: &Device, file: &MappedFile, begin: usize, end: usize) -> (Buffer, usize) {
    let page = page_size();
    let start = begin / page * page;
    let length = (end - start).div_ceil(page) * page;
    assert!(start + length <= file.page_length(), "the range lies inside the mapping");
    // SAFETY: the mapping is page aligned and covers `page_length` bytes; the
    // range is whole pages inside it, the buffer is dropped before the file,
    // and the kernels only read it.
    let memory = unsafe { file.bytes().as_ptr().add(start).cast_mut() };
    let buffer = unsafe { device.wrap_buffer(memory, length) }.expect("the range is wrapped");
    (buffer, begin - start)
}

fn bf16_elements(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

#[test]
#[ignore = "needs models/qwen3.5-9b; run with --ignored"]
fn sampled_rows_of_the_9b_tensors() {
    let dir = model_dir();
    assert!(dir.join("model.safetensors.index.json").is_file(), "the 9B is fetched under {}", dir.display());
    let device = device();
    let library = library(&device);
    let kernel = Nvfp4::new(&library).expect("the pipelines");
    let shards = Shards::open(&dir);
    let name = |layer: usize, kind: &str| format!("model.language_model.layers.{layer}.{kind}.weight");
    let started = Instant::now();

    // The amax of every tensor first, as the build computes them, on the GPU
    // and the CPU.
    let mut amax = BTreeMap::new();
    for layer in LAYERS {
        for (kind, _) in KINDS {
            let tensor = name(layer, kind);
            let (file, begin, end, _) = shards.locate(&tensor);
            let (buffer, offset) = wrap_range(&device, file, begin, end);
            let gpu = kernel
                .amax(&device, Operand { buffer: &buffer, offset }, ((end - begin) / 2) as u64)
                .expect("the amax kernel runs");
            let cpu = reference::nvfp4_amax(&bf16_elements(&file.bytes()[begin..end]));
            assert_eq!(gpu.to_bits(), cpu.to_bits(), "{tensor}: the amax");
            amax.insert(tensor, gpu);
        }
    }

    let mut random = Random(9);
    let mut seconds_by_kind: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut total_differing = 0;
    for layer in LAYERS {
        for (kind, _) in KINDS {
            let tensor = name(layer, kind);
            let own = amax[&tensor];
            // The pairs of the recipe (plan step 25): gate/up share the larger
            // amax before the search, in_proj_qkv/z are searched at their own
            // and exported at the larger, every other tensor takes its own.
            let pair = |a: &str, b: &str| amax[&name(layer, a)].max(amax[&name(layer, b)]);
            let amaxes = match kind {
                "mlp.gate_proj" | "mlp.up_proj" => Nvfp4Amaxes::own(pair("mlp.gate_proj", "mlp.up_proj")),
                "linear_attn.in_proj_qkv" | "linear_attn.in_proj_z" => {
                    Nvfp4Amaxes { sweep: own, export: pair("linear_attn.in_proj_qkv", "linear_attn.in_proj_z") }
                }
                _ => Nvfp4Amaxes::own(own),
            };
            let (file, begin, end, dims) = shards.locate(&tensor);
            let shape = Nvfp4Shape { rows: dims[0] as u32, columns: dims[1] as u32 };
            let (buffer, offset) = wrap_range(&device, file, begin, end);
            let wall = Instant::now();
            let (gpu, gpu_seconds) =
                kernel.quantize(&device, &shape, Operand { buffer: &buffer, offset }, amaxes).expect("the kernel runs");
            let wall = wall.elapsed().as_secs_f64();
            seconds_by_kind.entry(kind).or_default().push(wall);

            let weight = &file.bytes()[begin..end];
            let columns = shape.columns as usize;
            let words = columns / 8;
            let row_blocks = columns / 16;
            let mut differing = 0;
            let cpu_started = Instant::now();
            for _ in 0..SAMPLED_ROWS {
                let row = random.below(u64::from(shape.rows)) as usize;
                let elements = bf16_elements(&weight[row * columns * 2..(row + 1) * columns * 2]);
                let cpu = reference::nvfp4_quantize(&Nvfp4Shape { rows: 1, columns: shape.columns }, &elements, amaxes);
                let gpu_row = Nvfp4Tensor {
                    codes: gpu.codes[row * words..(row + 1) * words].to_vec(),
                    scales: gpu.scales[row * row_blocks..(row + 1) * row_blocks].to_vec(),
                    global_scale: gpu.global_scale,
                };
                differing += differing_bytes(&gpu_row, &cpu);
            }
            println!(
                "{tensor}: {} × {}, sweep {:e} export {:e}, GPU {:.3} s ({:.3} s wall), {SAMPLED_ROWS} rows on the CPU in {:.1} s, {differing} differing bytes",
                shape.rows,
                shape.columns,
                amaxes.sweep,
                amaxes.export,
                gpu_seconds,
                wall,
                cpu_started.elapsed().as_secs_f64()
            );
            total_differing += differing;
        }
    }

    let mut projected = 0.0;
    for (kind, count) in KINDS {
        let times = &seconds_by_kind[kind];
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!("{kind}: {mean:.3} s per tensor (wall, mean of {}), {count} in the 9B", times.len());
        projected += mean * count as f64;
    }
    println!(
        "projected nvfp4 quantisation of the 9B's 168 tensors: {projected:.1} s on this GPU (the MLX element-wise search took 379 s); the test ran {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(total_differing, 0, "the kernel and the CPU reference differ in {total_differing} bytes");
}
