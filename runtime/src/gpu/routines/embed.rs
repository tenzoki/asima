//! The `embed_sum_norm` routine: the input embedding of an encoder over a
//! packed batch, y = `LayerNorm`(word[id] + position[p] + type[t]), in fp32
//! (`runtime/gpu/kernels/embed.metal`, whose header states the operand
//! layout, the position rule and what an id beyond its table does), or the
//! plain sum where [`EmbedOptions::norm`] is off (the Qwen3 decoder's
//! lookup, `crate::model::decoder_qwen3`, step 41).
//!
//! An [`Embed`] is one table type, with or without a position table, with
//! or without a token-type table, with or without per-token type ids and
//! with or without the norm, bound to its pipeline. The tables are the model's own weights, read where
//! they lie as the linear routine reads its weights. The position of a token
//! is its index inside its sequence plus [`EmbedShape::position_offset`]: 0
//! for BERT, `pad_token_id + 1` for XLM-RoBERTa (`models/*/config.json`: 2
//! for every XLM-RoBERTa model of the model set, read on 2026-11-12). A
//! model whose positions enter the attention as rotations (the GTE encoder,
//! step 38) has no position table and sets [`EmbedOptions::position_table`]
//! off. A model whose `type_vocab_size` is 1 (the XLM-RoBERTa and GTE
//! models) or whose inputs are single texts (the BERT embedders) adds row 0
//! of its type table to every token and gives no type ids.

use super::super::{Constant, Error, Library, Pass, Pipeline};
use super::linear::WeightDtype;
use super::norm::given_exactly;
use super::{Extent, Operand, Precision, extent};

/// What a pipeline is made for: four independent flags, one function
/// constant of the kernel each.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedOptions {
    /// The element type of the three tables.
    pub dtype: WeightDtype,
    /// Whether the model has a position table; without one, nothing is
    /// added for the position.
    pub position_table: bool,
    /// Whether the model has a token-type table.
    pub type_table: bool,
    /// Whether a type id per token is given; without one, every token is
    /// type 0. Needs `type_table`.
    pub type_ids: bool,
    /// Whether the `LayerNorm` with the gamma and beta operands follows the
    /// sum; without it the sum is written as it is and the two operands are
    /// not given.
    pub norm: bool,
}

/// The shape of one dispatch: the batch, the tables and the output stride.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbedShape {
    /// The rows of the packed batch.
    pub tokens: u32,
    /// The sequences of the batch.
    pub sequences: u32,
    /// The length of the longest sequence; sets the grid.
    pub max_length: u32,
    /// The hidden size; at most [`Embed::MAX_WIDTH`].
    pub width: u32,
    /// The rows of the word table.
    pub vocab: u32,
    /// The rows of the position table; 0 without one.
    pub positions: u32,
    /// The rows of the type table; 0 without one.
    pub types: u32,
    /// Added to every position index.
    pub position_offset: u32,
    /// Row stride of `y`.
    pub ldy: u32,
    /// The epsilon of the `LayerNorm`.
    pub eps: f32,
}

impl EmbedShape {
    /// The tokens one threadgroup embeds: eight SIMD-groups, one each.
    pub const ROWS_PER_GROUP: u32 = 8;

    fn check(&self) -> Result<(), Error> {
        if self.tokens == 0 || self.sequences == 0 || self.max_length == 0 || self.width == 0 || self.vocab == 0 {
            return Err(Error::new(format!(
                "an empty embedding: tokens {}, sequences {}, max_length {}, width {}, vocab {}",
                self.tokens, self.sequences, self.max_length, self.width, self.vocab
            )));
        }
        if self.max_length > self.tokens {
            return Err(Error::new(format!("max_length {} exceeds the {} tokens", self.max_length, self.tokens)));
        }
        if self.width > Embed::MAX_WIDTH {
            return Err(Error::new(format!(
                "a width of {} exceeds the {} the kernel holds in registers",
                self.width,
                Embed::MAX_WIDTH
            )));
        }
        if self.ldy < self.width {
            return Err(Error::new(format!("ldy {} is below the width {}", self.ldy, self.width)));
        }
        if self.eps.is_nan() || self.eps < 0.0 {
            return Err(Error::new(format!("eps {} is not a non-negative number", self.eps)));
        }
        Ok(())
    }
}

/// The shape as the kernel reads it (`EmbedShape` of `embed.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ShapeArguments {
    tokens: u32,
    sequences: u32,
    width: u32,
    vocab: u32,
    positions: u32,
    types: u32,
    position_offset: u32,
    ldy: u32,
    eps: f32,
}

/// The operands of one dispatch. `position` is given exactly when the
/// configuration has a position table, `types` exactly when it has a type
/// table, `type_ids` exactly when it takes them.
#[derive(Debug, Clone, Copy)]
pub struct EmbedOperands<'a> {
    /// The token ids, `tokens` of `u32`.
    pub ids: Operand<'a>,
    /// The extent table, `sequences` entries.
    pub extents: Operand<'a>,
    /// The word table, `vocab` rows of `width`.
    pub word: Operand<'a>,
    /// The position table, `positions` rows of `width`.
    pub position: Option<Operand<'a>>,
    /// The type table, `types` rows of `width`.
    pub types: Option<Operand<'a>>,
    /// The type id per token, `tokens` of `u32`.
    pub type_ids: Option<Operand<'a>>,
    /// The `LayerNorm` scale, `width` values; given exactly when the
    /// configuration has the norm.
    pub gamma: Option<Operand<'a>>,
    /// The `LayerNorm` shift, `width` values; as `gamma`.
    pub beta: Option<Operand<'a>>,
    /// The output, `tokens` rows.
    pub y: Operand<'a>,
}

/// One configuration of the routine with its pipeline.
#[derive(Debug, Clone, Copy)]
pub struct Embed<'library> {
    pipeline: Pipeline<'library>,
    options: EmbedOptions,
    precision: Precision,
}

impl<'library> Embed<'library> {
    /// The widest row the instantiated kernel holds in registers.
    pub const MAX_WIDTH: u32 = 1024;

    /// The threads of one threadgroup.
    pub const THREADS: u32 = 32 * EmbedShape::ROWS_PER_GROUP;

    /// The pipeline for `options`, writing fp32 activations.
    pub fn new(library: &'library Library, options: EmbedOptions) -> Result<Self, Error> {
        Self::with_precision(library, options, Precision::F32)
    }

    /// [`Embed::new`] writing `y` in `precision`; the tables are read in
    /// their own type and the sum and the norm are fp32.
    pub fn with_precision(
        library: &'library Library,
        options: EmbedOptions,
        precision: Precision,
    ) -> Result<Self, Error> {
        if options.type_ids && !options.type_table {
            return Err(Error::new("type ids without a type table"));
        }
        let constants = [
            Constant::U32(0, options.dtype.constant()),
            Constant::Bool(1, options.type_table),
            Constant::Bool(2, options.type_ids),
            Constant::Bool(3, options.position_table),
            Constant::Bool(4, options.norm),
        ];
        let name = format!("embed_sum_norm_w{}{}", Self::MAX_WIDTH, precision.suffix());
        let pipeline = library.pipeline(&name, &constants)?;
        Ok(Embed { pipeline, options, precision })
    }

    /// The activation type of `y`.
    #[must_use]
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The options the pipeline was made for.
    #[must_use]
    pub fn options(&self) -> EmbedOptions {
        self.options
    }

    /// Encodes the embedding of `shape` into `pass`; each operand is checked
    /// against the shape and the configuration before anything is encoded.
    /// The ids and the extent table are read by the GPU; an id beyond its
    /// table marks the token's row NaN (kernel header).
    pub fn encode(&self, pass: &mut Pass, shape: &EmbedShape, operands: &EmbedOperands<'_>) -> Result<(), Error> {
        shape.check()?;
        given_exactly("position table", operands.position.is_some(), self.options.position_table)?;
        given_exactly("type table", operands.types.is_some(), self.options.type_table)?;
        given_exactly("type id operand", operands.type_ids.is_some(), self.options.type_ids)?;
        given_exactly("gamma", operands.gamma.is_some(), self.options.norm)?;
        given_exactly("beta", operands.beta.is_some(), self.options.norm)?;
        if self.options.position_table && shape.positions == 0 {
            return Err(Error::new("the pipeline takes a position table and the shape has no position rows"));
        }
        if self.options.type_table && shape.types == 0 {
            return Err(Error::new("the pipeline takes a type table and the shape has no type rows"));
        }
        let element = self.options.dtype.size();
        let table_rows = |rows: u32| rows as usize * shape.width as usize;
        operands.ids.check_aligned("ids", shape.tokens as usize, 4)?;
        operands.extents.check_aligned("extents", shape.sequences as usize, Extent::SIZE)?;
        operands.word.check_aligned("word", table_rows(shape.vocab), element)?;
        if let Some(position) = operands.position {
            position.check_aligned("position", table_rows(shape.positions), element)?;
        }
        if let Some(types) = operands.types {
            types.check_aligned("types", table_rows(shape.types), element)?;
        }
        if let Some(type_ids) = operands.type_ids {
            type_ids.check_aligned("type_ids", shape.tokens as usize, 4)?;
        }
        if let Some(gamma) = operands.gamma {
            gamma.check_aligned("gamma", shape.width as usize, 4)?;
        }
        if let Some(beta) = operands.beta {
            beta.check_aligned("beta", shape.width as usize, 4)?;
        }
        operands.y.check_aligned("y", extent(shape.tokens, shape.width, shape.ldy), self.precision.size())?;
        let arguments = ShapeArguments {
            tokens: shape.tokens,
            sequences: shape.sequences,
            width: shape.width,
            vocab: shape.vocab,
            positions: shape.positions,
            types: shape.types,
            position_offset: shape.position_offset,
            ldy: shape.ldy,
            eps: shape.eps,
        };

        pass.set_pipeline(self.pipeline)?;
        pass.set_buffer(0, operands.ids.buffer, operands.ids.offset)?;
        pass.set_buffer(1, operands.extents.buffer, operands.extents.offset)?;
        pass.set_buffer(2, operands.word.buffer, operands.word.offset)?;
        if let Some(position) = operands.position {
            pass.set_buffer(3, position.buffer, position.offset)?;
        }
        if let Some(types) = operands.types {
            pass.set_buffer(4, types.buffer, types.offset)?;
        }
        if let Some(type_ids) = operands.type_ids {
            pass.set_buffer(5, type_ids.buffer, type_ids.offset)?;
        }
        if let Some(gamma) = operands.gamma {
            pass.set_buffer(6, gamma.buffer, gamma.offset)?;
        }
        if let Some(beta) = operands.beta {
            pass.set_buffer(7, beta.buffer, beta.offset)?;
        }
        pass.set_buffer(8, operands.y.buffer, operands.y.offset)?;
        pass.set_bytes(9, &arguments)?;
        let blocks = shape.max_length.div_ceil(EmbedShape::ROWS_PER_GROUP);
        pass.dispatch_threads((blocks * Self::THREADS, shape.sequences, 1), (Self::THREADS, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> EmbedShape {
        EmbedShape {
            tokens: 10,
            sequences: 2,
            max_length: 7,
            width: 384,
            vocab: 100,
            positions: 512,
            types: 2,
            position_offset: 0,
            ldy: 384,
            eps: 1e-12,
        }
    }

    #[test]
    fn a_shape_checks_itself() {
        assert!(shape().check().is_ok());
        assert!(EmbedShape { max_length: 11, ..shape() }.check().is_err());
        assert!(EmbedShape { width: 1025, ldy: 1025, ..shape() }.check().is_err());
        assert!(EmbedShape { ldy: 383, ..shape() }.check().is_err());
        assert!(EmbedShape { vocab: 0, ..shape() }.check().is_err());
    }
}
