//! A model's weights: the safetensors files of a model directory, mapped,
//! validated and looked up by tensor name, and the memory check that runs
//! before any of it is computed on.
//!
//! [`Weights::open`] reads a single `model.safetensors` or a sharded set
//! (`model.safetensors.index.json` and the shards it names). Every file is
//! mapped read-only ([`mmap`]) and its header validated ([`safetensors`])
//! without a byte of the data section being touched; the 14B model's six
//! shards of 26 GiB cost their headers. [`Weights::wrap`] then hands every
//! file to the GPU as one buffer without a copy, and [`Weights::tensor`]
//! names a tensor as bytes on the CPU and as a buffer and offset on the GPU.
//! [`budget`] computes what the model will take and refuses one the machine
//! cannot hold.
//!
//! The errors, through [`Error`] with the codes of `error.rs`, each naming
//! the file: a directory without a weight file, a shard the index names and
//! the directory lacks, a tensor the index places in a shard that lacks it,
//! and a tensor asked for that no file holds are
//! [`Code::Missing`](crate::error::Code::Missing); a file that cannot be
//! opened or mapped is [`Code::Io`](crate::error::Code::Io); a header that
//! fails validation, an empty file, and a tensor two shards both hold are
//! [`Code::Format`](crate::error::Code::Format); a tensor asked for as a
//! weight whose dtype the runtime does not compute on is
//! [`Code::Unsupported`](crate::error::Code::Unsupported) naming the tensor
//! and its dtype; a model that exceeds the budget is
//! [`Code::Memory`](crate::error::Code::Memory).

pub mod budget;
pub mod mmap;
pub mod safetensors;

use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::gpu::routines::Operand;
use crate::gpu::routines::linear::WeightDtype;
use crate::gpu::{Buffer, Device};
use mmap::MappedFile;
use safetensors::{Dtype, Header, Index, TensorInfo};

/// The weight file of a model that has one.
pub const SINGLE_FILE: &str = "model.safetensors";
/// The index of a sharded set.
pub const INDEX_FILE: &str = "model.safetensors.index.json";

/// The weight files of one model, mapped and validated.
#[derive(Debug)]
pub struct Weights {
    /// The file every lookup error is attributed to: the single file or the
    /// index.
    origin: PathBuf,
    files: Vec<WeightFile>,
    /// Every tensor by name, sorted by name, as (file, index in its header).
    table: Vec<(String, usize, usize)>,
}

#[derive(Debug)]
struct WeightFile {
    mapped: MappedFile,
    header: Header,
}

/// One tensor of the table: its description, its bytes, and its place on
/// the GPU once the files are wrapped.
#[derive(Debug, Clone, Copy)]
pub struct Tensor<'a> {
    info: &'a TensorInfo,
    /// The dtype as the routines take it, settled when the tensor was
    /// looked up.
    weight_dtype: WeightDtype,
    file: &'a WeightFile,
}

impl<'a> Tensor<'a> {
    /// The name.
    #[must_use]
    pub fn name(&self) -> &'a str {
        &self.info.name
    }

    /// The element type as the file states it.
    #[must_use]
    pub fn dtype(&self) -> Dtype {
        self.info.dtype
    }

    /// The element type as the GPU routines take it.
    #[must_use]
    pub fn weight_dtype(&self) -> WeightDtype {
        self.weight_dtype
    }

    /// The dimensions; empty for a scalar.
    #[must_use]
    pub fn shape(&self) -> &'a [usize] {
        &self.info.shape
    }

    /// The number of elements.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.info.elements()
    }

    /// The file that holds the tensor.
    #[must_use]
    pub fn file(&self) -> &'a Path {
        self.file.mapped.path()
    }

    /// The byte offset of the first element inside its file, which is the
    /// offset inside the file's buffer.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.file.header.data_start() + self.info.begin
    }

    /// The bytes, read through the mapping.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        let start = self.offset();
        &self.file.mapped.bytes()[start..start + self.info.byte_len()]
    }

    /// The tensor on the GPU: its file's buffer and the offset inside it.
    /// An error until [`Weights::wrap`] has run.
    pub fn operand(&self) -> Result<Operand<'a>, Error> {
        match self.file.mapped.buffer() {
            Some(buffer) => Ok(Operand { buffer, offset: self.offset() }),
            None => Err(Error::io(format!(
                "tensor \"{}\" is asked for on the GPU and its file is not wrapped",
                self.name()
            ))
            .in_file(self.file())),
        }
    }
}

impl Weights {
    /// Opens the weights of the model directory `dir`: `model.safetensors`
    /// where it exists, else the sharded set of
    /// `model.safetensors.index.json`.
    pub fn open(dir: &Path) -> Result<Weights, Error> {
        let single = dir.join(SINGLE_FILE);
        if single.is_file() {
            return Weights::open_single(&single);
        }
        let index = dir.join(INDEX_FILE);
        if index.is_file() {
            return Weights::open_sharded(&index);
        }
        Err(Error::missing(format!("the directory holds neither {SINGLE_FILE} nor {INDEX_FILE}")).in_file(dir))
    }

    /// Opens one safetensors file as the whole table.
    pub fn open_single(path: &Path) -> Result<Weights, Error> {
        let file = WeightFile::open(path)?;
        let mut weights = Weights { origin: path.to_path_buf(), files: vec![file], table: Vec::new() };
        weights.build_table()?;
        Ok(weights)
    }

    /// Opens the sharded set the index file at `path` describes; the shards
    /// lie beside it.
    pub fn open_sharded(path: &Path) -> Result<Weights, Error> {
        let index = Index::read(path)?;
        let dir = path.parent().unwrap_or_else(|| Path::new(""));
        let mut files = Vec::with_capacity(index.shards().len());
        for shard in index.shards() {
            let shard_path = dir.join(shard);
            if !shard_path.is_file() {
                return Err(Error::missing(format!(
                    "the index names the shard {shard}, which is not in the directory"
                ))
                .in_file(path));
            }
            files.push(WeightFile::open(&shard_path)?);
        }
        for (tensor, shard) in index.weight_map() {
            if files[*shard].header.tensor(tensor).is_none() {
                return Err(Error::missing(format!(
                    "the index places tensor \"{tensor}\" in {}, which does not hold it",
                    index.shards()[*shard]
                ))
                .in_file(path));
            }
        }
        let mut weights = Weights { origin: path.to_path_buf(), files, table: Vec::new() };
        weights.build_table()?;
        Ok(weights)
    }

    /// Every tensor of every file, sorted by name; a name two files hold is
    /// a format error.
    fn build_table(&mut self) -> Result<(), Error> {
        let mut table: Vec<(String, usize, usize)> = self
            .files
            .iter()
            .enumerate()
            .flat_map(|(file, weight_file)| {
                weight_file
                    .header
                    .tensors()
                    .iter()
                    .enumerate()
                    .map(move |(index, tensor)| (tensor.name.clone(), file, index))
            })
            .collect();
        table.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some(pair) = table.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::format(format!(
                "tensor \"{}\" is in both {} and {}",
                pair[0].0,
                self.files[pair[0].1].mapped.path().display(),
                self.files[pair[1].1].mapped.path().display()
            ))
            .in_file(&self.origin));
        }
        self.table = table;
        Ok(())
    }

    /// Hands every file to the GPU as one buffer without a copy.
    pub fn wrap(&mut self, device: &Device) -> Result<(), Error> {
        for file in &mut self.files {
            file.mapped.wrap(device)?;
        }
        Ok(())
    }

    /// Whether every file is wrapped.
    #[must_use]
    pub fn is_wrapped(&self) -> bool {
        self.files.iter().all(|file| file.mapped.buffer().is_some())
    }

    /// The bytes of every weight file, in full: what the model maps, and
    /// what the memory check counts as its weights.
    #[must_use]
    pub fn file_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.mapped.len() as u64).sum()
    }

    /// The weight files in the order they were opened: the single file, or
    /// the shards as the index first names them.
    pub fn files(&self) -> impl Iterator<Item = &Path> {
        self.files.iter().map(|file| file.mapped.path())
    }

    /// The GPU buffers of the files, in the same order, once wrapped.
    pub fn buffers(&self) -> impl Iterator<Item = Option<&Buffer>> {
        self.files.iter().map(|file| file.mapped.buffer())
    }

    /// The `__metadata__` of every file, as (file, pairs).
    pub fn metadata(&self) -> impl Iterator<Item = (&Path, &[(String, String)])> {
        self.files.iter().map(|file| (file.mapped.path(), file.header.metadata()))
    }

    /// The number of tensors over every file, whatever their dtype.
    #[must_use]
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Whether no file holds a tensor.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Every tensor name, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.table.iter().map(|(name, _, _)| name.as_str())
    }

    /// The description of a tensor of any dtype, or `None` for a name no
    /// file holds.
    #[must_use]
    pub fn describe(&self, name: &str) -> Option<&TensorInfo> {
        let (file, index) = self.find(name)?;
        Some(&self.files[file].header.tensors()[index])
    }

    /// The tensor `name` as a weight: its dtype is one the runtime computes
    /// on. A missing name is [`Code::Missing`](crate::error::Code::Missing),
    /// another dtype [`Code::Unsupported`](crate::error::Code::Unsupported).
    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>, Error> {
        let Some((file, index)) = self.find(name) else {
            return Err(Error::missing(format!("tensor \"{name}\" is in no weight file")).in_file(&self.origin));
        };
        let file = &self.files[file];
        let info = &file.header.tensors()[index];
        let Some(weight_dtype) = info.dtype.weight() else {
            return Err(Error::unsupported(format!(
                "tensor \"{name}\" has dtype {}, which the runtime does not compute on (F32, F16 and BF16)",
                info.dtype
            ))
            .in_file(file.mapped.path()));
        };
        Ok(Tensor { info, weight_dtype, file })
    }

    /// The file and the index inside its header of the tensor `name`.
    fn find(&self, name: &str) -> Option<(usize, usize)> {
        let at = self.table.binary_search_by(|(known, _, _)| known.as_str().cmp(name)).ok()?;
        let (_, file, index) = self.table[at];
        Some((file, index))
    }
}

impl WeightFile {
    fn open(path: &Path) -> Result<WeightFile, Error> {
        let mapped = MappedFile::open(path)?;
        let header = Header::parse(mapped.bytes()).map_err(|error| error.in_file(path))?;
        Ok(WeightFile { mapped, header })
    }
}
