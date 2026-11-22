//! The kernel variants of the own path (plan step 32): for each kernel a
//! model's forward dispatches, its tunables as Metal preprocessor macros,
//! their M2 defaults, its Apple9 macro set where the M3 Max's sweep found
//! one (step 34), and the sweep grid that `make kernel-bench PART=variants`
//! measures around the defaults.
//!
//! # The macros
//!
//! Every tunable is a preprocessor macro of its kernel's source, which
//! states the same default under `#ifndef` (the test
//! `every_default_stands_in_its_source` holds the two together). A library
//! compiled with a [`MacroSet`] (`Device::compile_variant`) carries the set,
//! and the routines read the geometry they dispatch from it
//! (`Library::tunable`), so the kernel and its dispatch never disagree. The
//! M2 defaults are the values the kernels had before the variants, so a
//! forward over the M2 set computes what it computed then.
//!
//! # The kernels
//!
//! `attention`, `embed`, `gate`, `linear`, `norm` and `pool`: the kernels
//! the encoder forwards dispatch. `gated_mlp` (`mlp.metal`) has no variant,
//! because no model's forward dispatches it (issue 261118-1645); naming it
//! in an override is refused as having no Apple9 set.
//!
//! # Selection
//!
//! [`select`] decides the set of a load: on the M2 class every kernel takes
//! its M2 defaults; on the M3 class the kernels the routed member's entry
//! lists in `apple9_kernels` take their Apple9 set and the rest the M2
//! defaults; a model outside the routing table takes the M2 defaults
//! everywhere. The load option `kernel_variants` replaces the entry's list:
//! `m2` takes the M2 defaults for every kernel, `apple9:<k>,<k>` the Apple9
//! set for the kernels named. An Apple9 set on a device below Apple9 is
//! refused with [`Code::Unsupported`], naming the kernel and the family; so
//! is a kernel without an Apple9 set, named by an entry or a request, with
//! the reason it has none.
//!
//! # The Apple9 sets
//!
//! Companion plan `261116-2028-…`, step 34, under the user's ruling of
//! 2026-11-22 ("2"): a kernel's Apple9 set is the candidate that the M3
//! Max's sweep record [`APPLE9_SWEEP_RECORD`] admits as a finding by its own
//! finding rule (`FINDING_RULE` of `tools/kernel-bench/src/variants.rs`:
//! within the tolerance of `runtime/tests/kernel_f16.rs` against the M2
//! defaults of the same run, and faster than them in every timed round). The
//! record is the idle sweep of 2026-11-22, run at a one-minute load of 1.42;
//! the first M3 Max sweep, `20261120T200635Z.json`, ran at a load of 11.81
//! and is not the basis. A kernel whose sweep has no finding has no Apple9
//! set, and the table says why, with the figures.
//!
//! | Kernel | Apple9 set | Over the defaults' total median | Faster in |
//! |---|---|---|---|
//! | attention | `ATTENTION_BQ=64,ATTENTION_BK=32` | 0.9226 | 10 of 10 timed rounds |
//! | embed | `EMBED_ROWS_PER_GROUP=4` | 0.9383 | 10 of 10 |
//! | norm | `NORM_ROWS_PER_GROUP=4` | 0.9329 | 10 of 10 |
//! | pool | `POOL_THREADS=512` | 0.6379 | 10 of 10 |
//! | gate | none: no finding | best `GATE_THREADS=512` 1.0013 | 5 of 10 |
//! | linear | none: no finding | best `LINEAR_FILLING_TILES=128` 1.0005 | 6 of 10 |
//!
//! Admission makes a set a candidate and no more. Whether it ships for a
//! model is decided per model on the M3 Max by the lead test on the model's
//! total time (`make variant-selection MODEL=<m>`, step 35), and a shipped
//! set has its own closeness proof there (spec C8). Only pool's gap exceeds
//! the sweep's spreads; the other three gaps lie inside them, which the
//! ruling admits because the per-model session decides. The M2 defaults are
//! not changed by any of this: an M2 runs what it ran.

use std::fmt;

use crate::device::{ChipClass, M3_FAMILY};
use crate::error::{Code, Error};

/// A kernel that has tunables, by the name records and routing entries use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kernel {
    /// `attention_packed` of `attention.metal`.
    Attention,
    /// `embed_sum_norm` of `embed.metal`.
    Embed,
    /// `gated_activation` of `gate.metal`.
    Gate,
    /// `linear_small` and `linear_large` of `linear.metal`.
    Linear,
    /// `norm_residual` of `norm.metal`.
    Norm,
    /// `pool_normalise` of `pool.metal`.
    Pool,
}

/// The kernels of the own path that have no variant, with the reason the
/// refusal gives.
pub const WITHOUT_VARIANTS: [(&str, &str); 1] =
    [("mlp", "no model's forward dispatches gated_mlp (issue 261118-1645), so it has no Apple9 macro set")];

// The macro names the routines read.

/// The rows of `y` of the small tile.
pub const LINEAR_SMALL_TM: &str = "LINEAR_SMALL_TM";
/// The columns of `y` of the small tile.
pub const LINEAR_SMALL_TN: &str = "LINEAR_SMALL_TN";
/// The step along `k` of the small tile.
pub const LINEAR_SMALL_TK: &str = "LINEAR_SMALL_TK";
/// The SIMD-group rows of the small tile.
pub const LINEAR_SMALL_SGR: &str = "LINEAR_SMALL_SGR";
/// The SIMD-group columns of the small tile.
pub const LINEAR_SMALL_SGC: &str = "LINEAR_SMALL_SGC";
/// The rows of `y` of the large tile.
pub const LINEAR_LARGE_TM: &str = "LINEAR_LARGE_TM";
/// The columns of `y` of the large tile.
pub const LINEAR_LARGE_TN: &str = "LINEAR_LARGE_TN";
/// The step along `k` of the large tile.
pub const LINEAR_LARGE_TK: &str = "LINEAR_LARGE_TK";
/// The SIMD-group rows of the large tile.
pub const LINEAR_LARGE_SGR: &str = "LINEAR_LARGE_SGR";
/// The SIMD-group columns of the large tile.
pub const LINEAR_LARGE_SGC: &str = "LINEAR_LARGE_SGC";
/// The large tiles of a product from which it takes the large tile.
pub const LINEAR_FILLING_TILES: &str = "LINEAR_FILLING_TILES";
/// The query rows of one attention threadgroup.
pub const ATTENTION_BQ: &str = "ATTENTION_BQ";
/// The keys one attention threadgroup stages per step.
pub const ATTENTION_BK: &str = "ATTENTION_BK";
/// The tokens one embedding threadgroup embeds.
pub const EMBED_ROWS_PER_GROUP: &str = "EMBED_ROWS_PER_GROUP";
/// The rows one norm threadgroup holds.
pub const NORM_ROWS_PER_GROUP: &str = "NORM_ROWS_PER_GROUP";
/// The threads of one pooling threadgroup.
pub const POOL_THREADS: &str = "POOL_THREADS";
/// The threads of one gate threadgroup.
pub const GATE_THREADS: &str = "GATE_THREADS";

/// The M2 defaults, per kernel: the values the kernels had before the
/// variants (module header).
const ATTENTION_M2: &[(&str, u32)] = &[(ATTENTION_BQ, 32), (ATTENTION_BK, 32)];
const EMBED_M2: &[(&str, u32)] = &[(EMBED_ROWS_PER_GROUP, 8)];
const GATE_M2: &[(&str, u32)] = &[(GATE_THREADS, 256)];
const LINEAR_M2: &[(&str, u32)] = &[
    (LINEAR_SMALL_TM, 32),
    (LINEAR_SMALL_TN, 32),
    (LINEAR_SMALL_TK, 32),
    (LINEAR_SMALL_SGR, 2),
    (LINEAR_SMALL_SGC, 2),
    (LINEAR_LARGE_TM, 64),
    (LINEAR_LARGE_TN, 64),
    (LINEAR_LARGE_TK, 32),
    (LINEAR_LARGE_SGR, 4),
    (LINEAR_LARGE_SGC, 2),
    (LINEAR_FILLING_TILES, 96),
];
const NORM_M2: &[(&str, u32)] = &[(NORM_ROWS_PER_GROUP, 8)];
const POOL_M2: &[(&str, u32)] = &[(POOL_THREADS, 256)];

/// The sweep grid, per kernel: each entry changes the named macros of the
/// M2 defaults and keeps the rest, one tunable (or one tile) at a time.
/// Every linear tile in it is one the fixed instantiations of
/// `linear.metal` already compile; the attention blocks keep the kernel's
/// static assertions and its threadgroup memory under 32 KB.
const ATTENTION_GRID: &[&[(&str, u32)]] = &[&[(ATTENTION_BQ, 16)], &[(ATTENTION_BQ, 64)], &[(ATTENTION_BK, 16)]];
const EMBED_GRID: &[&[(&str, u32)]] = &[&[(EMBED_ROWS_PER_GROUP, 4)], &[(EMBED_ROWS_PER_GROUP, 16)]];
const GATE_GRID: &[&[(&str, u32)]] = &[&[(GATE_THREADS, 128)], &[(GATE_THREADS, 512)]];
const LINEAR_GRID: &[&[(&str, u32)]] = &[
    &[(LINEAR_SMALL_TN, 64)],
    &[(LINEAR_SMALL_TM, 64)],
    &[(LINEAR_LARGE_TK, 16), (LINEAR_LARGE_SGR, 2)],
    &[(LINEAR_LARGE_SGR, 2)],
    &[(LINEAR_FILLING_TILES, 64)],
    &[(LINEAR_FILLING_TILES, 128)],
];
const NORM_GRID: &[&[(&str, u32)]] = &[&[(NORM_ROWS_PER_GROUP, 4)], &[(NORM_ROWS_PER_GROUP, 16)]];
const POOL_GRID: &[&[(&str, u32)]] = &[&[(POOL_THREADS, 128)], &[(POOL_THREADS, 512)]];

/// The sweep record every Apple9 set rests on (module header, `# The Apple9
/// sets`), relative to the workspace root.
pub const APPLE9_SWEEP_RECORD: &str = "bench/results/kernel-variants/apple-m3-max-128gb/20261122T123702Z.json";
/// The timed rounds of that record.
pub const APPLE9_SWEEP_TIMED_ROUNDS: u32 = 10;

/// What the sweep record found for a kernel's Apple9 set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finding {
    /// The `label` of the candidate in the record, `sweep<n>`.
    pub label: &'static str,
    /// Its total median over the defaults', `best_over_defaults`, to four
    /// places.
    pub over_defaults: f64,
    /// The timed rounds of [`APPLE9_SWEEP_TIMED_ROUNDS`] in which it was
    /// faster than the defaults.
    pub faster_rounds: u32,
}

/// A kernel's Apple9 entry: the macros that differ from the M2 defaults
/// with the finding that admits them, or the reason there is no set.
enum Apple9Entry {
    Set(&'static [(&'static str, u32)], Finding),
    Without(&'static str),
}

// The Apple9 entries (module header, `# The Apple9 sets`), each from the
// kernel's block of APPLE9_SWEEP_RECORD; the figures are the record's
// over_defaults and faster_than_defaults_in_timed_rounds.

/// sweep2 `ATTENTION_BQ=64,ATTENTION_BK=32`: total median 1.504e-3 s against
/// the defaults' 1.630e-3 s (spreads 2.00e-4 and 2.09e-4), ratio 0.9226,
/// faster in 10 of 10 timed rounds, output equal to the defaults'.
const ATTENTION_APPLE9: Apple9Entry =
    Apple9Entry::Set(&[(ATTENTION_BQ, 64)], Finding { label: "sweep2", over_defaults: 0.9226, faster_rounds: 10 });
/// sweep1 `EMBED_ROWS_PER_GROUP=4`: 4.061e-4 s against 4.328e-4 s (spreads
/// 8.04e-5 and 8.62e-5), ratio 0.9383, faster in 10 of 10.
const EMBED_APPLE9: Apple9Entry = Apple9Entry::Set(
    &[(EMBED_ROWS_PER_GROUP, 4)],
    Finding { label: "sweep1", over_defaults: 0.9383, faster_rounds: 10 },
);
/// No finding: the fastest candidate within tolerance is the defaults
/// themselves (8.038e-5 s, spread 7.58e-6).
const GATE_APPLE9: Apple9Entry = Apple9Entry::Without(
    "the M3 Max's sweep 20261122T123702Z has no finding for it: GATE_THREADS=512 took 1.0013 of the defaults' total median and was faster in 5 of 10 timed rounds, GATE_THREADS=128 took 1.5586 and was faster in 0",
);
/// No finding: the fastest candidate within tolerance is the defaults
/// themselves (2.693e-2 s, spread 7.54e-4); every candidate's ratio, with its
/// faster rounds of 10, is in the reason.
const LINEAR_APPLE9: Apple9Entry = Apple9Entry::Without(
    "the M3 Max's sweep 20261122T123702Z has no finding for it: LINEAR_FILLING_TILES=128 took 1.0005 of the defaults' total median and was faster in 6 of 10 timed rounds, LINEAR_FILLING_TILES=64 1.0013 in 1, LINEAR_LARGE_SGR=2 1.0117 in 0, LINEAR_LARGE_TK=16 with LINEAR_LARGE_SGR=2 1.0312 in 0, LINEAR_SMALL_TM=64 1.0375 in 0, LINEAR_SMALL_TN=64 1.0446 in 0",
);
/// sweep1 `NORM_ROWS_PER_GROUP=4`: 4.067e-4 s against 4.360e-4 s (spreads
/// 6.05e-5 and 5.85e-5), ratio 0.9329, faster in 10 of 10.
const NORM_APPLE9: Apple9Entry = Apple9Entry::Set(
    &[(NORM_ROWS_PER_GROUP, 4)],
    Finding { label: "sweep1", over_defaults: 0.9329, faster_rounds: 10 },
);
/// sweep2 `POOL_THREADS=512`: 1.847e-4 s against 2.895e-4 s (spreads
/// 1.30e-5 and 1.84e-5), ratio 0.6379, faster in 10 of 10; the one gap
/// beyond both spreads.
const POOL_APPLE9: Apple9Entry =
    Apple9Entry::Set(&[(POOL_THREADS, 512)], Finding { label: "sweep2", over_defaults: 0.6379, faster_rounds: 10 });

impl Kernel {
    /// Every kernel with tunables, sorted by name.
    pub const ALL: [Kernel; 6] =
        [Kernel::Attention, Kernel::Embed, Kernel::Gate, Kernel::Linear, Kernel::Norm, Kernel::Pool];

    /// The kernel's name in records, routing entries and the load option.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Attention => "attention",
            Kernel::Embed => "embed",
            Kernel::Gate => "gate",
            Kernel::Linear => "linear",
            Kernel::Norm => "norm",
            Kernel::Pool => "pool",
        }
    }

    /// The kernel of `name`, if it is one with tunables.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Kernel> {
        Kernel::ALL.into_iter().find(|kernel| kernel.name() == name)
    }

    /// The source the kernel's library compiles.
    #[must_use]
    pub fn source(self) -> &'static str {
        match self {
            Kernel::Attention => super::ATTENTION_SOURCE,
            Kernel::Embed => super::EMBED_SOURCE,
            Kernel::Gate => super::GATE_SOURCE,
            Kernel::Linear => super::LINEAR_SOURCE,
            Kernel::Norm => super::NORM_SOURCE,
            Kernel::Pool => super::POOL_SOURCE,
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    fn m2_table(self) -> &'static [(&'static str, u32)] {
        match self {
            Kernel::Attention => ATTENTION_M2,
            Kernel::Embed => EMBED_M2,
            Kernel::Gate => GATE_M2,
            Kernel::Linear => LINEAR_M2,
            Kernel::Norm => NORM_M2,
            Kernel::Pool => POOL_M2,
        }
    }

    fn grid_table(self) -> &'static [&'static [(&'static str, u32)]] {
        match self {
            Kernel::Attention => ATTENTION_GRID,
            Kernel::Embed => EMBED_GRID,
            Kernel::Gate => GATE_GRID,
            Kernel::Linear => LINEAR_GRID,
            Kernel::Norm => NORM_GRID,
            Kernel::Pool => POOL_GRID,
        }
    }

    /// The kernel's tunables, the names of its macros.
    #[must_use]
    pub fn tunables(self) -> Vec<&'static str> {
        self.m2_table().iter().map(|(name, _)| *name).collect()
    }

    /// The M2 defaults.
    #[must_use]
    pub fn m2_defaults(self) -> MacroSet {
        MacroSet { values: self.m2_table().to_vec() }
    }

    fn apple9_entry(self) -> &'static Apple9Entry {
        match self {
            Kernel::Attention => &ATTENTION_APPLE9,
            Kernel::Embed => &EMBED_APPLE9,
            Kernel::Gate => &GATE_APPLE9,
            Kernel::Linear => &LINEAR_APPLE9,
            Kernel::Norm => &NORM_APPLE9,
            Kernel::Pool => &POOL_APPLE9,
        }
    }

    /// The Apple9 set, where the M3 Max's sweep found one (module header,
    /// `# The Apple9 sets`): the M2 defaults with the finding's macros.
    #[must_use]
    pub fn apple9(self) -> Option<Apple9Set> {
        match self.apple9_entry() {
            Apple9Entry::Set(changes, finding) => Some(Apple9Set {
                macros: changes.iter().fold(self.m2_defaults(), |set, (name, value)| set.with(name, *value)),
                finding: *finding,
            }),
            Apple9Entry::Without(_) => None,
        }
    }

    /// Why the kernel has no Apple9 set, or `None` where it has one.
    #[must_use]
    pub fn without_apple9(self) -> Option<&'static str> {
        match self.apple9_entry() {
            Apple9Entry::Set(..) => None,
            Apple9Entry::Without(reason) => Some(reason),
        }
    }

    /// The kernels that have an Apple9 set, sorted by name.
    #[must_use]
    pub fn with_apple9() -> Vec<Kernel> {
        Kernel::ALL.into_iter().filter(|kernel| kernel.apple9().is_some()).collect()
    }

    /// The macro set of `variant`; the Apple9 variant of a kernel without an
    /// Apple9 set is [`Code::Unsupported`], which [`select`] refuses first.
    pub fn macros(self, variant: Variant) -> Result<MacroSet, Error> {
        match variant {
            Variant::M2 => Ok(self.m2_defaults()),
            Variant::Apple9 => self.apple9().map(|set| set.macros).ok_or_else(|| {
                Error::new(
                    Code::Unsupported,
                    format!("the kernel {self} has no Apple9 macro set: {}", self.without_apple9().unwrap_or_default()),
                )
            }),
        }
    }

    /// The sweep grid: the candidates around the M2 defaults, without the
    /// defaults themselves.
    #[must_use]
    pub fn sweep_grid(self) -> Vec<MacroSet> {
        let defaults = self.m2_defaults();
        self.grid_table()
            .iter()
            .map(|changes| changes.iter().fold(defaults.clone(), |set, (name, value)| set.with(name, *value)))
            .collect()
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The M2 default of the macro `name`, from whichever kernel has it.
#[must_use]
pub fn default_value(name: &str) -> Option<u32> {
    Kernel::ALL
        .iter()
        .flat_map(|kernel| kernel.m2_table())
        .find(|(macro_name, _)| *macro_name == name)
        .map(|(_, value)| *value)
}

/// Values for some or all of a kernel's macros.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroSet {
    values: Vec<(&'static str, u32)>,
}

impl MacroSet {
    /// The value of the macro `name`, if the set has it.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<u32> {
        self.values.iter().find(|(macro_name, _)| *macro_name == name).map(|(_, value)| *value)
    }

    /// The macros in their order.
    #[must_use]
    pub fn values(&self) -> &[(&'static str, u32)] {
        &self.values
    }

    /// The set with the macro `name` at `value`, added when it is absent.
    #[must_use]
    pub fn with(&self, name: &'static str, value: u32) -> MacroSet {
        let mut values = self.values.clone();
        match values.iter_mut().find(|(macro_name, _)| *macro_name == name) {
            Some(entry) => entry.1 = value,
            None => values.push((name, value)),
        }
        MacroSet { values }
    }

    /// The text form, `NAME=value,NAME=value` in the set's order.
    #[must_use]
    pub fn text(&self) -> String {
        self.values.iter().map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(",")
    }
}

impl fmt::Display for MacroSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text())
    }
}

/// A kernel's Apple9 set and the finding of [`APPLE9_SWEEP_RECORD`] that
/// admits it.
#[derive(Debug, Clone, PartialEq)]
pub struct Apple9Set {
    /// The macros: the M2 defaults with the finding's values.
    pub macros: MacroSet,
    /// What the sweep record found for the set.
    pub finding: Finding,
}

/// The variant one kernel takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Variant {
    /// The M2 defaults.
    M2,
    /// The Apple9 set.
    Apple9,
}

impl Variant {
    /// `m2` or `apple9`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Variant::M2 => "m2",
            Variant::Apple9 => "apple9",
        }
    }
}

/// The variant of every kernel with tunables: what one load compiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VariantSet {
    variants: [Variant; Kernel::ALL.len()],
}

impl VariantSet {
    /// The M2 defaults for every kernel.
    pub const M2: VariantSet = VariantSet { variants: [Variant::M2; Kernel::ALL.len()] };

    /// The Apple9 set for `kernels`, the M2 defaults for the rest. A kernel
    /// without an Apple9 set is refused when its library is compiled
    /// ([`Kernel::macros`]); [`select`] refuses it before.
    #[must_use]
    pub fn apple9(kernels: &[Kernel]) -> VariantSet {
        let mut set = VariantSet::M2;
        for kernel in kernels {
            set.variants[kernel.index()] = Variant::Apple9;
        }
        set
    }

    /// The variant `kernel` takes.
    #[must_use]
    pub fn variant(&self, kernel: Kernel) -> Variant {
        self.variants[kernel.index()]
    }

    /// The kernels that take their Apple9 set, sorted.
    #[must_use]
    pub fn apple9_kernels(&self) -> Vec<Kernel> {
        Kernel::ALL.into_iter().filter(|kernel| self.variant(*kernel) == Variant::Apple9).collect()
    }

    /// The text form over `kernels`, `<kernel>=<m2|apple9>,…` sorted by
    /// kernel and each named once; `""` for none.
    #[must_use]
    pub fn text(&self, kernels: &[Kernel]) -> String {
        let mut kernels = kernels.to_vec();
        kernels.sort();
        kernels.dedup();
        kernels.iter().map(|kernel| format!("{kernel}={}", self.variant(*kernel).name())).collect::<Vec<_>>().join(",")
    }
}

impl fmt::Display for VariantSet {
    /// The text form over every kernel with tunables.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text(&Kernel::ALL))
    }
}

/// The kernel `name` names, for an Apple9 set: an unknown name is an
/// argument error; a kernel without variants, or with variants and no
/// Apple9 set, is unsupported.
fn apple9_kernel(name: &str, source: &str) -> Result<Kernel, Error> {
    if let Some(kernel) = Kernel::from_name(name) {
        return match kernel.without_apple9() {
            None => Ok(kernel),
            Some(reason) => Err(Error::new(
                Code::Unsupported,
                format!("{source} names the kernel {name}, which has no Apple9 macro set: {reason}"),
            )),
        };
    }
    if let Some((_, reason)) = WITHOUT_VARIANTS.iter().find(|(without, _)| *without == name) {
        return Err(Error::new(Code::Unsupported, format!("{source} names the kernel {name}: {reason}")));
    }
    let known = Kernel::ALL.map(Kernel::name).join(", ");
    Err(Error::argument(format!("{source} names the kernel {name:?}, which is none of {known}")))
}

/// The set the load option `kernel_variants` asks for: `m2`, or
/// `apple9:<k>,<k>` with at least one kernel.
pub fn parse_request(text: &str) -> Result<VariantSet, Error> {
    if text == "m2" {
        return Ok(VariantSet::M2);
    }
    let Some(list) = text.strip_prefix("apple9:") else {
        return Err(Error::argument(format!(
            "kernel_variants is {text:?}; it is \"m2\" or \"apple9:<kernel>,<kernel>\""
        )));
    };
    let names: Vec<&str> = list.split(',').collect();
    if names.iter().any(|name| name.is_empty()) {
        return Err(Error::argument(format!("kernel_variants {text:?} names an empty kernel")));
    }
    let kernels = names.iter().map(|name| apple9_kernel(name, "kernel_variants")).collect::<Result<Vec<_>, _>>()?;
    Ok(VariantSet::apple9(&kernels))
}

/// The set of a load (module header, `# Selection`): `requested` is the
/// load option, which replaces the routed entry's `apple9_kernels`;
/// `family` is the device's highest Apple GPU family.
pub fn select(class: ChipClass, family: u32, entry: &[String], requested: Option<&str>) -> Result<VariantSet, Error> {
    let set = match requested {
        Some(text) => parse_request(text)?,
        None => match class {
            ChipClass::M2 => VariantSet::M2,
            ChipClass::M3 => {
                let kernels = entry
                    .iter()
                    .map(|name| apple9_kernel(name, "the routing entry's apple9_kernels"))
                    .collect::<Result<Vec<_>, _>>()?;
                VariantSet::apple9(&kernels)
            }
        },
    };
    if family < M3_FAMILY
        && let Some(kernel) = set.apple9_kernels().first()
    {
        return Err(Error::new(
            Code::Unsupported,
            format!(
                "the Apple9 variant of the kernel {kernel} needs GPU family Apple{M3_FAMILY}; this device's family is Apple{family}"
            ),
        ));
    }
    Ok(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_default_stands_in_its_source() {
        for kernel in Kernel::ALL {
            for (name, value) in kernel.m2_defaults().values() {
                let line = format!("#ifndef {name}\n#define {name} {value}\n#endif");
                assert!(kernel.source().contains(&line), "{kernel}: the source does not state {name} = {value}");
            }
        }
    }

    #[test]
    fn the_apple9_sets_are_the_findings_of_the_m3_maxs_sweep() {
        let texts: Vec<(Kernel, String)> =
            Kernel::with_apple9().into_iter().map(|kernel| (kernel, kernel.apple9().unwrap().macros.text())).collect();
        assert_eq!(
            texts,
            [
                (Kernel::Attention, "ATTENTION_BQ=64,ATTENTION_BK=32".to_string()),
                (Kernel::Embed, "EMBED_ROWS_PER_GROUP=4".to_string()),
                (Kernel::Norm, "NORM_ROWS_PER_GROUP=4".to_string()),
                (Kernel::Pool, "POOL_THREADS=512".to_string()),
            ]
        );
        for kernel in Kernel::with_apple9() {
            let set = kernel.apple9().unwrap();
            assert_ne!(set.macros, kernel.m2_defaults(), "{kernel}");
            assert!(kernel.sweep_grid().contains(&set.macros), "{kernel}: the set is a candidate of the grid");
            assert_eq!(set.finding.faster_rounds, APPLE9_SWEEP_TIMED_ROUNDS, "{kernel}: faster in every timed round");
            assert!(set.finding.over_defaults < 1.0, "{kernel}");
            assert!(kernel.without_apple9().is_none());
            assert_eq!(kernel.macros(Variant::Apple9).unwrap(), set.macros);
        }
        for kernel in [Kernel::Gate, Kernel::Linear] {
            assert!(kernel.apple9().is_none(), "{kernel}");
            assert!(kernel.without_apple9().unwrap().contains("no finding"), "{kernel}");
            assert_eq!(kernel.macros(Variant::Apple9).unwrap_err().code(), Code::Unsupported);
        }
        for kernel in Kernel::ALL {
            assert_eq!(kernel.macros(Variant::M2).unwrap(), kernel.m2_defaults());
        }
    }

    #[test]
    fn every_grid_candidate_differs_from_the_defaults_in_known_macros() {
        for kernel in Kernel::ALL {
            let defaults = kernel.m2_defaults();
            let grid = kernel.sweep_grid();
            assert!(!grid.is_empty(), "{kernel}");
            for candidate in grid {
                assert_ne!(candidate, defaults, "{kernel}");
                assert_eq!(candidate.values().len(), defaults.values().len(), "{kernel}: {candidate}");
            }
        }
    }

    #[test]
    fn the_text_form_is_sorted_and_names_each_kernel_once() {
        let set = VariantSet::apple9(&[Kernel::Linear]);
        assert_eq!(
            set.text(&[Kernel::Norm, Kernel::Linear, Kernel::Attention, Kernel::Linear]),
            "attention=m2,linear=apple9,norm=m2"
        );
        assert_eq!(set.text(&[]), "");
        assert_eq!(VariantSet::M2.to_string(), "attention=m2,embed=m2,gate=m2,linear=m2,norm=m2,pool=m2");
    }

    #[test]
    fn a_request_parses_or_is_refused() {
        assert_eq!(parse_request("m2").unwrap(), VariantSet::M2);
        assert_eq!(parse_request("apple9:pool,norm").unwrap().apple9_kernels(), vec![Kernel::Norm, Kernel::Pool]);
        assert_eq!(parse_request("apple9:mlp").unwrap_err().code(), Code::Unsupported);
        for without in ["linear", "gate"] {
            let refused = parse_request(&format!("apple9:norm,{without}")).unwrap_err();
            assert_eq!(refused.code(), Code::Unsupported);
            assert!(
                refused.reason().contains(without) && refused.reason().contains("no Apple9 macro set"),
                "{}",
                refused.reason()
            );
        }
        assert_eq!(parse_request("apple9:conv").unwrap_err().code(), Code::Argument);
        assert_eq!(parse_request("apple9:").unwrap_err().code(), Code::Argument);
        assert_eq!(parse_request("m3").unwrap_err().code(), Code::Argument);
    }

    #[test]
    fn selection_follows_the_class_the_entry_and_the_request() {
        let pool = vec!["pool".to_string()];
        assert_eq!(select(ChipClass::M2, 8, &[], None).unwrap(), VariantSet::M2);
        let m3 = select(ChipClass::M3, 9, &pool, None).unwrap();
        assert_eq!(m3.apple9_kernels(), vec![Kernel::Pool]);
        assert_eq!(select(ChipClass::M3, 9, &[], None).unwrap(), VariantSet::M2);
        assert_eq!(select(ChipClass::M3, 9, &pool, Some("m2")).unwrap(), VariantSet::M2);
        let refused = select(ChipClass::M2, 8, &[], Some("apple9:pool")).unwrap_err();
        assert_eq!(refused.code(), Code::Unsupported);
        assert!(refused.reason().contains("pool") && refused.reason().contains("Apple8"), "{}", refused.reason());
        let entry = select(ChipClass::M3, 9, &["linear".to_string()], None).unwrap_err();
        assert_eq!(entry.code(), Code::Unsupported);
        assert!(entry.reason().contains("routing entry") && entry.reason().contains("linear"), "{}", entry.reason());
    }

    #[test]
    fn every_tunable_has_a_default() {
        for name in [
            LINEAR_SMALL_TM,
            LINEAR_LARGE_SGC,
            LINEAR_FILLING_TILES,
            ATTENTION_BQ,
            ATTENTION_BK,
            EMBED_ROWS_PER_GROUP,
            NORM_ROWS_PER_GROUP,
            POOL_THREADS,
            GATE_THREADS,
        ] {
            assert!(default_value(name).is_some(), "{name}");
        }
    }
}
