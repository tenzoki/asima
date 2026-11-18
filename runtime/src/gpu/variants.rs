//! The kernel variants of the own path (plan step 32): for each kernel a
//! model's forward dispatches, its tunables as Metal preprocessor macros,
//! their M2 defaults, one Apple9 macro set, and the sweep grid that
//! `make kernel-bench PART=variants` measures around the defaults.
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
//! refused with [`Code::Unsupported`], naming the kernel and the family.
//!
//! # The Apple9 sets
//!
//! Each is the M2 defaults until a sweep on an M3 machine measures a better
//! one; [`Apple9Set::measured`] says which, and is `false` for every kernel
//! today.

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

    /// The Apple9 set; every kernel with tunables has one (module header).
    #[must_use]
    pub fn apple9(self) -> Apple9Set {
        Apple9Set { macros: self.m2_defaults(), measured: false }
    }

    /// The macro set of `variant`.
    #[must_use]
    pub fn macros(self, variant: Variant) -> MacroSet {
        match variant {
            Variant::M2 => self.m2_defaults(),
            Variant::Apple9 => self.apple9().macros,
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

/// A kernel's Apple9 set and whether a sweep on an Apple9 machine measured
/// it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Apple9Set {
    /// The macros.
    pub macros: MacroSet,
    /// `false` while the set is the M2 defaults, not yet measured.
    pub measured: bool,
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

    /// The Apple9 set for `kernels`, the M2 defaults for the rest.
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
/// argument error, a kernel without variants is unsupported.
fn apple9_kernel(name: &str, source: &str) -> Result<Kernel, Error> {
    if let Some(kernel) = Kernel::from_name(name) {
        return Ok(kernel);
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
    fn the_apple9_sets_are_not_yet_measured() {
        for kernel in Kernel::ALL {
            let set = kernel.apple9();
            assert_eq!(set.macros, kernel.m2_defaults());
            assert!(!set.measured);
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
        assert_eq!(parse_request("apple9:norm,linear").unwrap().apple9_kernels(), vec![Kernel::Linear, Kernel::Norm]);
        assert_eq!(parse_request("apple9:mlp").unwrap_err().code(), Code::Unsupported);
        assert_eq!(parse_request("apple9:conv").unwrap_err().code(), Code::Argument);
        assert_eq!(parse_request("apple9:").unwrap_err().code(), Code::Argument);
        assert_eq!(parse_request("m3").unwrap_err().code(), Code::Argument);
    }

    #[test]
    fn selection_follows_the_class_the_entry_and_the_request() {
        let linear = vec!["linear".to_string()];
        assert_eq!(select(ChipClass::M2, 8, &[], None).unwrap(), VariantSet::M2);
        let m3 = select(ChipClass::M3, 9, &linear, None).unwrap();
        assert_eq!(m3.apple9_kernels(), vec![Kernel::Linear]);
        assert_eq!(select(ChipClass::M3, 9, &[], None).unwrap(), VariantSet::M2);
        assert_eq!(select(ChipClass::M3, 9, &linear, Some("m2")).unwrap(), VariantSet::M2);
        let refused = select(ChipClass::M2, 8, &[], Some("apple9:linear")).unwrap_err();
        assert_eq!(refused.code(), Code::Unsupported);
        assert!(refused.reason().contains("linear") && refused.reason().contains("Apple8"), "{}", refused.reason());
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
