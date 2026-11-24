//! The build of a quantised MLX file into the cache: the cache module's
//! format for the MLX path ([`MlxQuantisedFile`], a
//! [`CachedFormat`]), whose writer is the build loop of companion plan
//! `261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`, step
//! 25 (layer plan `261115-1524-…`, `### The quantisation ruling and the
//! cache`, "The streaming build within the budget").
//!
//! # The loop
//!
//! The cache (`crate::cache`) runs it on a miss, under its lock, into the
//! partial file, after the budget's build term has admitted it
//! (`crate::weights::budget`, `# The build`):
//!
//! 1. Every output tensor's name, type and shape follows from the recipe
//!    (`super::recipe`) before anything is computed; the header goes to the
//!    streaming writer (`crate::weights::safetensors_write`) first.
//! 2. The amax of every nvfp4 tensor, through the own kernel's
//!    `nvfp4_amax`, each tensor's pages wrapped as a GPU buffer of their own
//!    and released before the next; then the sweep and export amax of each
//!    from the recipe's fused pairs, which need both members' amaxes before
//!    either is searched.
//! 3. Tensor by tensor in header order: an nvfp4 tensor through the own
//!    kernel's `nvfp4_quantize` on its wrapped pages; an mxfp8 or affine
//!    tensor through `mlx_quantize` on a copy of it in an MLX array, then
//!    MLX's buffer cache cleared; a bf16 tensor converted on the host where
//!    the recipe changes its values, else copied; a kept tensor copied. Each
//!    result is written and every buffer released before the next tensor.
//!
//! The process holds one tensor's worth at a time beside the mapped source,
//! whose pages are the system's to drop, and that is what the build term
//! counts. A write that fails stops the loop, and the cache removes the
//! partial; nothing is quantised into memory instead (C5.10).
//!
//! # The file
//!
//! A safetensors file in the harness rung's layout under the published
//! names (`super::recipe`, `# The schemes`), with the cache's stamp in its
//! `__metadata__` as strings under the `asirl.` keys of [`Stamp::KEYS`]
//! beside `format: mlx`, the key MLX's own writer sets: the source files as
//! a JSON array of strings, the versions in decimal, and the total length
//! in [`TOTAL_DIGITS`] decimal digits with leading zeros, so that the
//! header's length does not depend on the length it states.
//!
//! [`FORMAT_VERSION`] changes with the layout or the stamp; [`QUANTISER_VERSION`]
//! with any routine whose output the file holds: the own nvfp4 kernel, the
//! recipe, the transforms, or the mlx-c pin (`runtime/foreign-libraries.json`).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use super::recipe::{Entry, Recipe, Scheme, Transform};
use crate::cache::{CachedFormat, Stamp};
use crate::error::Error;
use crate::gpu::reference::{bf16_to_f32, f32_to_bf16};
use crate::gpu::routines::Operand;
use crate::gpu::routines::nvfp4::{self, Nvfp4, Nvfp4Amaxes, Nvfp4Shape};
use crate::gpu::{Device, Library};
use crate::json::Value;
use crate::weights::Weights;
use crate::weights::mmap::MappedFile;
use crate::weights::safetensors::{Dtype, Header};
use crate::weights::safetensors_write::{Layout, Writer, quoted};

/// The version of the file's layout and stamp.
pub const FORMAT_VERSION: u32 = 1;

/// The version of what computes the tensors (module header, `# The file`).
pub const QUANTISER_VERSION: u32 = 1;

/// The digits of the stamped total length.
pub const TOTAL_DIGITS: usize = 20;

/// The elements converted on the host per piece written.
const CONVERT_CHUNK: usize = 1 << 16;

/// The words of nvfp4 codes written per piece.
const CODE_CHUNK: usize = 1 << 18;

/// What one build measured, for the step's report and the memory record.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BuildReport {
    /// The seconds of the whole loop, header to last tensor.
    pub seconds: f64,
    /// The seconds of the amax pass over the nvfp4 tensors.
    pub amax_seconds: f64,
    /// The seconds of the nvfp4 tensors, wrapped, quantised and written.
    pub nvfp4_seconds: f64,
    /// The seconds the GPU spent in `nvfp4_quantize`, summed.
    pub nvfp4_gpu_seconds: f64,
    /// The seconds of the mxfp8 and affine tensors through `mlx_quantize`.
    pub mlx_seconds: f64,
    /// The tensors written.
    pub tensors: usize,
    /// The largest range wrapped at once as a GPU buffer, in bytes: the
    /// build's file term under the ruled reading.
    pub largest_wrapped: usize,
}

/// The quantised MLX file of one model and configuration, as the cache
/// builds and accepts it (module header).
pub struct MlxQuantisedFile<'w> {
    weights: &'w Weights,
    recipe: Recipe,
    report: Cell<Option<BuildReport>>,
}

impl std::fmt::Debug for MlxQuantisedFile<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxQuantisedFile").field("weights", &self.recipe.weights()).finish_non_exhaustive()
    }
}

impl<'w> MlxQuantisedFile<'w> {
    /// The file `recipe` describes, built from the published `weights`.
    #[must_use]
    pub fn new(weights: &'w Weights, recipe: Recipe) -> MlxQuantisedFile<'w> {
        MlxQuantisedFile { weights, recipe, report: Cell::new(None) }
    }

    /// The recipe.
    #[must_use]
    pub fn recipe(&self) -> &Recipe {
        &self.recipe
    }

    /// What the last build through this value measured; `None` where it has
    /// built nothing.
    #[must_use]
    pub fn report(&self) -> Option<BuildReport> {
        self.report.get()
    }

    /// The layout of the file stamped with `stamp`.
    pub fn layout(&self, stamp: &Stamp) -> Result<Layout, Error> {
        Layout::new(self.recipe.outputs(), &stamp_metadata(stamp))
    }

    /// The build loop (module header, `# The loop`).
    fn build(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<BuildReport, Error> {
        let started = Instant::now();
        let layout = self.layout(stamp)?;
        let mut writer = Writer::begin(&layout, out)?;
        let mut report = BuildReport::default();

        // The GPU and MLX are reached on a miss alone, and only where the
        // recipe has tensors for them.
        let gpu = if self.recipe.nvfp4().next().is_some() { Some(Gpu::open()?) } else { None };
        let kernel = gpu.as_ref().map(|gpu| Nvfp4::new(&gpu.library)).transpose()?;
        let amax_started = Instant::now();
        let amaxes = match (&gpu, &kernel) {
            (Some(gpu), Some(kernel)) => self.amaxes(&gpu.device, kernel, &mut report)?,
            _ => BTreeMap::new(),
        };
        report.amax_seconds = amax_started.elapsed().as_secs_f64();
        let needs_mlx =
            self.recipe.entries().iter().any(|entry| matches!(entry.scheme, Scheme::Mxfp8 | Scheme::Affine { .. }));
        let stream = if needs_mlx { Some(super::Stream::default_gpu()?) } else { None };

        for entry in self.recipe.entries() {
            let tensor_started = Instant::now();
            match entry.scheme {
                Scheme::Nvfp4 => {
                    let (Some(gpu), Some(kernel)) = (&gpu, &kernel) else {
                        return Err(Error::internal("an nvfp4 tensor without the GPU"));
                    };
                    let amaxes = amaxes
                        .get(entry.stem())
                        .copied()
                        .ok_or_else(|| Error::internal(format!("no amaxes for {}", entry.source)))?;
                    report.nvfp4_gpu_seconds +=
                        self.nvfp4(entry, &gpu.device, kernel, amaxes, &mut writer, &mut report)?;
                    report.nvfp4_seconds += tensor_started.elapsed().as_secs_f64();
                }
                Scheme::Mxfp8 => {
                    let stream = stream.as_ref().ok_or_else(|| Error::internal("an mxfp8 tensor without MLX"))?;
                    self.mlx(entry, c"mxfp8", 32, 8, stream, &mut writer)?;
                    report.mlx_seconds += tensor_started.elapsed().as_secs_f64();
                }
                Scheme::Affine { bits, group } => {
                    let stream = stream.as_ref().ok_or_else(|| Error::internal("an affine tensor without MLX"))?;
                    self.mlx(entry, c"affine", group, bits, stream, &mut writer)?;
                    report.mlx_seconds += tensor_started.elapsed().as_secs_f64();
                }
                Scheme::Bf16(transform) => self.bf16(entry, transform, &mut writer)?,
                Scheme::Kept => {
                    let tensor = self.weights.tensor(&entry.source)?;
                    writer.tensor(&entry.source, tensor.bytes())?;
                }
            }
            report.tensors += entry.outputs().len();
        }
        writer.finish()?;
        report.seconds = started.elapsed().as_secs_f64();
        Ok(report)
    }

    /// The amax pass: every nvfp4 tensor's own amax on the GPU, one wrapped
    /// range at a time, then the amaxes of the fused pairs.
    fn amaxes(
        &self,
        device: &Device,
        kernel: &Nvfp4<'_>,
        report: &mut BuildReport,
    ) -> Result<BTreeMap<String, Nvfp4Amaxes>, Error> {
        let mut own = BTreeMap::new();
        for entry in self.recipe.nvfp4() {
            let tensor = self.weights.tensor(&entry.source)?;
            let range = tensor.wrap_range(device)?;
            report.largest_wrapped = report.largest_wrapped.max(range.len());
            let amax = kernel
                .amax(device, Operand { buffer: range.buffer(), offset: range.offset() }, tensor.elements() as u64)
                .map_err(|error| Error::from(error).in_file(tensor.file()))?;
            own.insert(entry.stem().to_owned(), amax);
        }
        self.recipe.amaxes(&own)
    }

    /// One nvfp4 tensor: wrapped, quantised, written; the GPU's seconds.
    fn nvfp4(
        &self,
        entry: &Entry,
        device: &Device,
        kernel: &Nvfp4<'_>,
        amaxes: Nvfp4Amaxes,
        writer: &mut Writer<'_>,
        report: &mut BuildReport,
    ) -> Result<f64, Error> {
        let tensor = self.weights.tensor(&entry.source)?;
        let (rows, columns) = entry.matrix();
        let shape = Nvfp4Shape {
            rows: u32::try_from(rows).map_err(|_| Error::unsupported(format!("{} has {rows} rows", entry.source)))?,
            columns: u32::try_from(columns)
                .map_err(|_| Error::unsupported(format!("{} has {columns} columns", entry.source)))?,
        };
        let (quantised, seconds) = {
            let range = tensor.wrap_range(device)?;
            report.largest_wrapped = report.largest_wrapped.max(range.len());
            kernel
                .quantize(device, &shape, Operand { buffer: range.buffer(), offset: range.offset() }, amaxes)
                .map_err(|error| Error::from(error).in_file(tensor.file()))?
        };
        let [codes, global_scale, scales] = output_names(entry)?;
        for chunk in quantised.codes.chunks(CODE_CHUNK) {
            let bytes: Vec<u8> = chunk.iter().flat_map(|word| word.to_le_bytes()).collect();
            writer.piece(&codes, &bytes)?;
        }
        writer.tensor(&global_scale, &quantised.global_scale.to_le_bytes())?;
        writer.tensor(&scales, &quantised.scales)?;
        Ok(seconds)
    }

    /// One mxfp8 or affine tensor through `mlx_quantize`, on a copy of it in
    /// an MLX array; MLX's buffer cache is cleared once it is written.
    fn mlx(
        &self,
        entry: &Entry,
        mode: &CStr,
        group: u32,
        bits: u32,
        stream: &super::Stream,
        writer: &mut Writer<'_>,
    ) -> Result<(), Error> {
        let tensor = self.weights.tensor(&entry.source)?;
        let (rows, columns) = entry.matrix();
        {
            let outputs = {
                let weight = super::Array::from_bf16_bytes(tensor.bytes(), &[rows, columns])?;
                super::quantize(&weight, group, bits, mode, stream)?
            };
            let refs: Vec<&super::Array> = outputs.iter().collect();
            super::eval(&refs)?;
            let specs = entry.outputs();
            if specs.len() != outputs.len() {
                return Err(Error::internal(format!(
                    "mlx_quantize returned {} arrays for {} and the recipe writes {}",
                    outputs.len(),
                    entry.source,
                    specs.len()
                )));
            }
            for (spec, array) in specs.iter().zip(&outputs) {
                let dtype = match spec.dtype {
                    Dtype::U32 => super::Dtype::Uint32,
                    Dtype::U8 => super::Dtype::Uint8,
                    Dtype::BF16 => super::Dtype::Bfloat16,
                    other => return Err(Error::internal(format!("{} is written as {other}", spec.name))),
                };
                if array.dtype()? != dtype || array.shape() != spec.shape {
                    return Err(Error::internal(format!(
                        "mlx_quantize gave {} as {:?} of shape {:?}, and the recipe writes {} of shape {:?}",
                        spec.name,
                        array.dtype()?,
                        array.shape(),
                        spec.dtype,
                        spec.shape
                    )));
                }
                writer.tensor(&spec.name, array.bytes()?)?;
            }
        }
        super::clear_cache()
    }

    /// One bf16 tensor: copied where its bytes stay, else converted on the
    /// host piece by piece (`super::recipe`, `# The values of the harness's
    /// rung`).
    fn bf16(&self, entry: &Entry, transform: Transform, writer: &mut Writer<'_>) -> Result<(), Error> {
        let tensor = self.weights.tensor(&entry.source)?;
        let bytes = tensor.bytes();
        let offset = transform == Transform::OffsetByOne;
        match tensor.dtype() {
            Dtype::BF16 if !offset => writer.tensor(&entry.source, bytes),
            Dtype::BF16 => {
                for chunk in bytes.chunks(CONVERT_CHUNK * 2) {
                    let out: Vec<u8> = chunk
                        .chunks_exact(2)
                        .flat_map(|pair| {
                            f32_to_bf16(bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])) + 1.0).to_le_bytes()
                        })
                        .collect();
                    writer.piece(&entry.source, &out)?;
                }
                Ok(())
            }
            Dtype::F32 => {
                for chunk in bytes.chunks(CONVERT_CHUNK * 4) {
                    let out: Vec<u8> = chunk
                        .chunks_exact(4)
                        .flat_map(|word| {
                            let value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                            f32_to_bf16(if offset { value + 1.0 } else { value }).to_le_bytes()
                        })
                        .collect();
                    writer.piece(&entry.source, &out)?;
                }
                Ok(())
            }
            other => Err(Error::unsupported(format!("tensor \"{}\" is {other}, and is written as bf16", entry.source))),
        }
    }
}

/// The names of an nvfp4 entry's three outputs, in the order written.
fn output_names(entry: &Entry) -> Result<[String; 3], Error> {
    let names: Vec<String> = entry.outputs().into_iter().map(|spec| spec.name).collect();
    names.try_into().map_err(|_| Error::internal(format!("{} is no nvfp4 entry of three outputs", entry.source)))
}

/// The own Metal device and the nvfp4 library, opened on a build that has
/// nvfp4 tensors.
struct Gpu {
    device: Device,
    library: Library,
}

impl Gpu {
    fn open() -> Result<Gpu, Error> {
        let device = Device::open()?;
        let library = nvfp4::compile(&device)?;
        Ok(Gpu { device, library })
    }
}

impl CachedFormat for MlxQuantisedFile<'_> {
    fn extension(&self) -> &'static str {
        "safetensors"
    }

    fn format_version(&self) -> u32 {
        FORMAT_VERSION
    }

    fn quantiser_version(&self) -> u32 {
        QUANTISER_VERSION
    }

    fn total_len(&self, stamp: &Stamp) -> Result<u64, Error> {
        Ok(self.layout(stamp)?.total_len())
    }

    fn write(&self, stamp: &Stamp, out: &mut dyn Write) -> Result<(), Error> {
        let report = self.build(stamp, out)?;
        self.report.set(Some(report));
        Ok(())
    }

    fn read_stamp(&self, path: &Path) -> Result<Stamp, Error> {
        read_stamp(path)
    }
}

/// The `__metadata__` strings of a file stamped with `stamp` (module
/// header, `# The file`).
#[must_use]
pub fn stamp_metadata(stamp: &Stamp) -> Vec<(String, String)> {
    let [sha, files, weights, format, quantiser, total] = Stamp::KEYS;
    let file_list: Vec<String> = stamp.source_files.iter().map(|name| quoted(name)).collect();
    vec![
        ("format".to_owned(), "mlx".to_owned()),
        (sha.to_owned(), stamp.source_sha256.clone()),
        (files.to_owned(), format!("[{}]", file_list.join(","))),
        (weights.to_owned(), stamp.weights.clone()),
        (format.to_owned(), stamp.format_version.to_string()),
        (quantiser.to_owned(), stamp.quantiser_version.to_string()),
        (total.to_owned(), format!("{:0width$}", stamp.total_bytes, width = TOTAL_DIGITS)),
    ]
}

/// The stamp of the safetensors file at `path`; a key missing or not
/// readable is [`Code::Missing`](crate::error::Code::Missing).
pub fn read_stamp(path: &Path) -> Result<Stamp, Error> {
    let mapped = MappedFile::open(path)?;
    let header = Header::parse(mapped.bytes()).map_err(|error| error.in_file(path))?;
    let metadata = header.metadata();
    let [sha, files, weights, format, quantiser, total] = Stamp::KEYS;
    let missing = |key: &str| Error::missing(format!("the file carries no readable {key}")).in_file(path);
    let get = |key: &str| {
        metadata.iter().find(|(known, _)| known == key).map(|(_, value)| value.as_str()).ok_or_else(|| missing(key))
    };
    let number = |key: &str| get(key)?.parse::<u64>().map_err(|_| missing(key));
    let source_files = Value::parse(get(files)?.as_bytes())
        .ok()
        .and_then(|value| {
            value.as_array().and_then(|items| items.iter().map(|item| item.as_str().map(str::to_owned)).collect())
        })
        .ok_or_else(|| missing(files))?;
    Ok(Stamp {
        source_sha256: get(sha)?.to_owned(),
        source_files,
        weights: get(weights)?.to_owned(),
        format_version: u32::try_from(number(format)?).map_err(|_| missing(format))?,
        quantiser_version: u32::try_from(number(quantiser)?).map_err(|_| missing(quantiser))?,
        total_bytes: number(total)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stamp_is_written_at_a_length_that_does_not_depend_on_the_total() {
        let mut stamp = Stamp {
            source_sha256: "ab".repeat(32),
            source_files: vec!["model-1.safetensors".into(), "odd \"name\".safetensors".into()],
            weights: "nvfp4mo_mxfp8".into(),
            format_version: FORMAT_VERSION,
            quantiser_version: QUANTISER_VERSION,
            total_bytes: 7,
        };
        let short = stamp_metadata(&stamp);
        stamp.total_bytes = 123_456_789_012;
        let long = stamp_metadata(&stamp);
        let length = |metadata: &[(String, String)]| metadata.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
        assert_eq!(length(&short), length(&long));
        assert_eq!(long.last().map(|(_, value)| value.as_str()), Some("00000000123456789012"));
        let list = Value::parse(short[2].1.as_bytes()).expect("the files as a JSON array");
        assert_eq!(list.as_array().map(<[Value]>::len), Some(2));
    }
}
