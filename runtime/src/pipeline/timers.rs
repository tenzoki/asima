//! Timers per pipeline stage (plan step 32): where the wall time of an
//! embedding call goes, on the CPU and on the GPU, so that the throughput
//! work acts on what is measured and on nothing else.
//!
//! A [`Timers`] value is handed into the pipeline by [`crate::model::Model::embed_timed`];
//! the plain [`crate::model::Model::embed`] hands none, and the pipeline
//! then takes no time stamp and encodes every batch into one command
//! buffer as before, so the timed path costs nothing when it is off.
//!
//! Two kinds of stage are kept apart, because they are measured
//! differently:
//!
//! - A [`CpuStage`] is wall time between two `Instant`s around the stage's
//!   code: tokenisation, packing, the upload of ids and extents, the whole
//!   GPU section from the first encode to the last completion, the read of
//!   the output buffer, and the reorder into the caller's order.
//! - A [`GpuStage`] is GPU time: with timers on, the pipeline's sink commits
//!   **one command buffer per dispatch** and attributes the command
//!   buffer's `GPUEndTime − GPUStartTime` to the dispatch's stage kind, the
//!   method of the kernel bound's stage split (`tools/kernel-bench`,
//!   `bench/results/kernel-bounds/encoders.json`, `stages.how`). The host
//!   module offers no per-dispatch counter, so this is the finest timing
//!   there is; the shares hold, and the GPU total carries the extra command
//!   buffers, which is why the timed wall time is above the plain one and is
//!   printed beside it, never in its place.
//!
//! `make closeness` does not print them; the wall-time measurement of
//! `runtime/tests/closeness.rs` prints one timed pass when `ASIRL_TIMERS=1`
//! is set (its header says how).

use std::fmt;
use std::time::Instant;

/// A stage timed on the CPU by wall time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuStage {
    /// Tokenisation of every text, in parallel.
    Tokenise,
    /// Sorting by length and packing into batches.
    Pack,
    /// Writing the ids and extents into GPU buffers.
    Upload,
    /// From the first encode to the last completion: encoding, waiting, and
    /// the GPU itself.
    Gpu,
    /// Reading the pooled rows out of the output buffer.
    Download,
    /// Putting the vectors back into the caller's order.
    Reorder,
}

impl CpuStage {
    /// Every CPU stage, in pipeline order.
    pub const ALL: [CpuStage; 6] =
        [CpuStage::Tokenise, CpuStage::Pack, CpuStage::Upload, CpuStage::Gpu, CpuStage::Download, CpuStage::Reorder];

    /// The stage's name in the table.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            CpuStage::Tokenise => "tokenise",
            CpuStage::Pack => "pack",
            CpuStage::Upload => "upload",
            CpuStage::Gpu => "gpu section",
            CpuStage::Download => "download",
            CpuStage::Reorder => "reorder",
        }
    }
}

/// A kind of GPU dispatch of the encoder path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuStage {
    /// `embed_sum_norm`.
    Embedding,
    /// The query, key and value projections, fused or not.
    Projection,
    /// `attention_packed`.
    Attention,
    /// The attention output projection.
    Output,
    /// `norm_residual`, both norms of a layer.
    Norm,
    /// `norm_residual` over the head groups of the queries and the keys,
    /// the Qwen3 path's per-head norms (`crate::model::decoder_qwen3`).
    HeadNorm,
    /// The intermediate product with the fused activation, the GTE path's
    /// `up_gate_proj` product, or the Qwen3 path's fused `gated_mlp`.
    Intermediate,
    /// `gated_activation`, the gate of the GTE path's feed-forward block.
    Gate,
    /// The down product.
    Down,
    /// `pool_normalise`.
    Pool,
    /// The label head over the last hidden state (`crate::model::heads`):
    /// the token classifier, or the first-token pooling with the dense and
    /// output products of the sequence classifier.
    Head,
}

impl GpuStage {
    /// Every GPU stage, in the order of a layer.
    pub const ALL: [GpuStage; 11] = [
        GpuStage::Embedding,
        GpuStage::Projection,
        GpuStage::Attention,
        GpuStage::Output,
        GpuStage::Norm,
        GpuStage::HeadNorm,
        GpuStage::Intermediate,
        GpuStage::Gate,
        GpuStage::Down,
        GpuStage::Pool,
        GpuStage::Head,
    ];

    /// The stage's name in the table.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            GpuStage::Embedding => "embedding",
            GpuStage::Projection => "qkv projection",
            GpuStage::Attention => "attention",
            GpuStage::Output => "output projection",
            GpuStage::Norm => "norm + residual",
            GpuStage::HeadNorm => "q/k head norm",
            GpuStage::Intermediate => "intermediate (gelu)",
            GpuStage::Gate => "gate",
            GpuStage::Down => "down projection",
            GpuStage::Pool => "pooling",
            GpuStage::Head => "label head",
        }
    }

    /// Whether the stage is a `linear` product.
    #[must_use]
    pub fn is_linear(self) -> bool {
        matches!(self, GpuStage::Projection | GpuStage::Output | GpuStage::Intermediate | GpuStage::Down)
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The accumulated times of one or more calls (module header).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Timers {
    cpu: [f64; CpuStage::ALL.len()],
    gpu: [f64; GpuStage::ALL.len()],
    dispatches: [u64; GpuStage::ALL.len()],
    /// The wall seconds of every call added together.
    total: f64,
    /// The command buffers committed.
    command_buffers: u64,
    /// The calls added.
    calls: u64,
}

impl Timers {
    /// Timers with nothing recorded.
    #[must_use]
    pub fn new() -> Self {
        Timers::default()
    }

    /// Runs `stage` and records its wall time.
    pub fn time<T>(&mut self, stage: CpuStage, body: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let value = body();
        self.add_cpu(stage, started.elapsed().as_secs_f64());
        value
    }

    /// Records `seconds` of wall time under `stage`, for a stage whose span
    /// is not one closure.
    pub fn add_cpu(&mut self, stage: CpuStage, seconds: f64) {
        self.cpu[stage as usize] += seconds;
    }

    /// Records the wall time of a whole call.
    pub fn add_call(&mut self, seconds: f64) {
        self.total += seconds;
        self.calls += 1;
    }

    /// Records one dispatch of `stage` that ran `gpu_seconds` in its own
    /// command buffer.
    pub fn add_dispatch(&mut self, stage: GpuStage, gpu_seconds: f64) {
        self.gpu[stage.index()] += gpu_seconds;
        self.dispatches[stage.index()] += 1;
        self.command_buffers += 1;
    }

    /// The wall seconds of `stage` over every call.
    #[must_use]
    pub fn cpu_seconds(&self, stage: CpuStage) -> f64 {
        self.cpu[stage as usize]
    }

    /// The GPU seconds of `stage` over every call.
    #[must_use]
    pub fn gpu_seconds(&self, stage: GpuStage) -> f64 {
        self.gpu[stage.index()]
    }

    /// The dispatches of `stage` over every call.
    #[must_use]
    pub fn dispatches(&self, stage: GpuStage) -> u64 {
        self.dispatches[stage.index()]
    }

    /// The GPU seconds of every stage together.
    #[must_use]
    pub fn gpu_total(&self) -> f64 {
        self.gpu.iter().sum()
    }

    /// The wall seconds of every call together.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.total
    }

    /// The share of `stage` in the GPU total, 0 when nothing ran.
    #[must_use]
    pub fn gpu_share(&self, stage: GpuStage) -> f64 {
        let total = self.gpu_total();
        if total > 0.0 { self.gpu_seconds(stage) / total } else { 0.0 }
    }

    /// Adds every figure of `other` to this value.
    pub fn merge(&mut self, other: &Timers) {
        for (mine, theirs) in self.cpu.iter_mut().zip(&other.cpu) {
            *mine += theirs;
        }
        for (mine, theirs) in self.gpu.iter_mut().zip(&other.gpu) {
            *mine += theirs;
        }
        for (mine, theirs) in self.dispatches.iter_mut().zip(&other.dispatches) {
            *mine += theirs;
        }
        self.total += other.total;
        self.command_buffers += other.command_buffers;
        self.calls += other.calls;
    }
}

impl fmt::Display for Timers {
    /// Two tables: the CPU stages with their share of the call's wall time,
    /// the GPU stages with their share of the GPU total and their dispatch
    /// count.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let share = |seconds: f64, of: f64| if of > 0.0 { 100.0 * seconds / of } else { 0.0 };
        writeln!(
            f,
            "timers: {} calls, {:.3} s wall, {} command buffers (one per dispatch); gpu total {:.3} s",
            self.calls,
            self.total,
            self.command_buffers,
            self.gpu_total()
        )?;
        writeln!(f, "  {:<22} {:>9} {:>7}", "cpu stage (wall)", "seconds", "share")?;
        for stage in CpuStage::ALL {
            let seconds = self.cpu_seconds(stage);
            writeln!(f, "  {:<22} {seconds:>9.4} {:>6.1}%", stage.name(), share(seconds, self.total))?;
        }
        writeln!(f, "  {:<22} {:>9} {:>7} {:>10}", "gpu stage", "seconds", "share", "dispatches")?;
        for stage in GpuStage::ALL {
            let seconds = self.gpu_seconds(stage);
            writeln!(
                f,
                "  {:<22} {seconds:>9.4} {:>6.1}% {:>10}",
                stage.name(),
                share(seconds, self.gpu_total()),
                self.dispatches(stage)
            )?;
        }
        let linear: f64 =
            GpuStage::ALL.iter().filter(|stage| stage.is_linear()).map(|&stage| self.gpu_seconds(stage)).sum();
        write!(f, "  {:<22} {linear:>9.4} {:>6.1}%", "every linear", share(linear, self.gpu_total()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_accumulate_and_shares_follow_the_totals() {
        let mut timers = Timers::new();
        let value = timers.time(CpuStage::Tokenise, || 7);
        assert_eq!(value, 7);
        assert!(timers.cpu_seconds(CpuStage::Tokenise) >= 0.0);
        assert_eq!(timers.cpu_seconds(CpuStage::Pack).to_bits(), 0.0f64.to_bits());
        timers.add_dispatch(GpuStage::Projection, 0.3);
        timers.add_dispatch(GpuStage::Projection, 0.1);
        timers.add_dispatch(GpuStage::Attention, 0.1);
        timers.add_call(1.0);
        assert_eq!(timers.dispatches(GpuStage::Projection), 2);
        assert_eq!(timers.dispatches(GpuStage::Pool), 0);
        assert!((timers.gpu_total() - 0.5).abs() < 1e-12);
        assert!((timers.gpu_share(GpuStage::Projection) - 0.8).abs() < 1e-12);
        assert_eq!(timers.gpu_share(GpuStage::Pool).to_bits(), 0.0f64.to_bits());
        assert!((timers.total() - 1.0).abs() < 1e-12);

        let mut sum = Timers::new();
        sum.merge(&timers);
        sum.merge(&timers);
        assert_eq!(sum.dispatches(GpuStage::Attention), 2);
        assert!((sum.gpu_total() - 1.0).abs() < 1e-12);
        assert!((sum.total() - 2.0).abs() < 1e-12);
        assert_eq!(sum.command_buffers, 6);
        assert_eq!(sum.calls, 2);

        let text = sum.to_string();
        assert!(text.contains("qkv projection"), "{text}");
        assert!(text.contains("80.0%"), "{text}");
        assert!(text.contains("every linear"), "{text}");
        assert_eq!(Timers::new().gpu_share(GpuStage::Norm).to_bits(), 0.0f64.to_bits(), "no division by zero");
    }

    #[test]
    fn every_stage_is_listed_once_and_the_linear_kinds_are_the_four_products() {
        assert_eq!(GpuStage::ALL.len(), 11);
        assert_eq!(GpuStage::ALL.iter().filter(|stage| stage.is_linear()).count(), 4);
        for (index, stage) in GpuStage::ALL.iter().enumerate() {
            assert_eq!(stage.index(), index);
        }
        for (index, stage) in CpuStage::ALL.iter().enumerate() {
            assert_eq!(*stage as usize, index);
        }
    }
}
