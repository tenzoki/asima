//! The GPU floor and the chip class (spec C8 and C9; step 29 of the plan
//! `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1`).
//!
//! asirl runs on a Mac whose GPU supports the Apple8 family, the M2's, or a
//! later one. [`classify`] maps the highest Apple GPU family the device
//! supports to one of three answers, a partition of the family numbers with
//! no gap and no overlap:
//!
//! | Family | Answer |
//! |---|---|
//! | below 8 | refused, [`Code::Unsupported`], naming the chip and the floor |
//! | 8 | [`ChipClass::M2`], the M2 class |
//! | 9 and above | [`ChipClass::M3`], the M3 class |
//!
//! [`chip_class`] answers it for this machine. It reads the family of the
//! default GPU through the Metal host module without opening a device
//! ([`crate::gpu::default_gpu_family`]) and the chip's name from the sysctl
//! `machdep.cpu.brand_string`, and caches the answer for the process, a
//! refusal included. Where that sysctl cannot be read, Metal's name of the
//! GPU stands in, which on Apple Silicon names the same chip.
//!
//! Every load runs it first: `asirl_model_load` (`crate::capi`) before it
//! opens the device, and [`crate::model::Model::load`] before it reads a
//! file, so it runs before the router, the budget check and any call into
//! mlx-c or llama.cpp. `asirl_device_chip_class` runs it alone. A refusal is
//! an [`Error`] returned as a value: the calling process keeps running
//! (spec C6.2). The router and the variant selection take the class from
//! here and from nowhere else.
//!
//! # What runs before the check
//!
//! The check is own code that runs at the first load. Code that runs
//! earlier, when the image is loaded, is the static initialisers of the
//! linked archives. In the test binaries and in the example programs
//! (`__TEXT,__init_offsets`, read with `otool` and resolved with `atos` on
//! 2026-11-17) they are the C++ static constructors of `error.cpp` in
//! `libmlxc.a` and of `device.cpp`, `metal.cpp` and two `fft.cpp` in
//! `libmlx.a`, all of MLX's build, which names no CPU target and so takes
//! clang's default `apple-m1`. No other foreign archive is linked yet:
//! llama.cpp's, built for `apple-m2`, join from layer plan step 11 on
//! (`docs/interface.md`, "The GPU floor is the M2"). The own objects are
//! built for `apple-m1`, so the check itself uses no instruction an M1
//! lacks.
//!
//! # What was not tried
//!
//! No Mac below the M2 was available. The refusal is shown by [`classify`]
//! over every family from 0 to 63 (the unit test here) and over 1, 7, 8, 9
//! and 10 (`runtime/tests/device.rs`), and by a load in a child
//! process with the family injected through
//! [`inject_gpu_family_for_tests`] (`runtime/tests/device.rs`), never on an
//! M1.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

use crate::error::{Code, Error};

/// The lowest Apple GPU family asirl runs on: Apple8, the M2's.
pub const FLOOR_FAMILY: u32 = 8;

/// The lowest Apple GPU family of the M3 class: Apple9, the M3's.
pub const M3_FAMILY: u32 = 9;

/// The class of chip a load runs under, picked by the GPU family (spec C9).
/// The numbers are the C interface's `ASIRL_CHIP_CLASS_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ChipClass {
    /// GPU family Apple8: the M2 generation.
    M2 = 1,
    /// GPU family Apple9 or later: the M3 generation and after.
    M3 = 2,
}

impl ChipClass {
    /// The integer the C interface returns for this class.
    #[must_use]
    pub fn number(self) -> i32 {
        self as i32
    }

    /// The class's name in records and routing entries: `m2` or `m3`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ChipClass::M2 => "m2",
            ChipClass::M3 => "m3",
        }
    }
}

/// The answer for the highest Apple GPU family `family` of the chip named
/// `chip` (module header): below [`FLOOR_FAMILY`] refused with
/// [`Code::Unsupported`] naming the chip and the floor, [`FLOOR_FAMILY`]
/// the M2 class, [`M3_FAMILY`] and above the M3 class.
pub fn classify(family: u32, chip: &str) -> Result<ChipClass, Error> {
    if family < FLOOR_FAMILY {
        return Err(Error::new(
            Code::Unsupported,
            format!(
                "the chip {chip} (GPU family Apple{family}) is below asirl's floor, the M2 (GPU family Apple{FLOOR_FAMILY})"
            ),
        ));
    }
    if family < M3_FAMILY { Ok(ChipClass::M2) } else { Ok(ChipClass::M3) }
}

/// The answer of this process, set once by the first [`chip_class`] or by
/// [`inject_gpu_family_for_tests`], with the GPU family it was given (0
/// where the device could not be read).
static CLASS: OnceLock<(Result<ChipClass, Error>, u32)> = OnceLock::new();

/// The chip class of this machine, or the refusal below the floor
/// (module header). The first call reads the device and the chip's name;
/// every later call returns the same answer.
pub fn chip_class() -> Result<ChipClass, Error> {
    CLASS.get_or_init(probe).0.clone()
}

/// The highest Apple GPU family the chip class of this process was decided
/// from: the device's, or the injected one. A refusal that names the
/// device's family (the kernel variants of `gpu::variants`) reads it here,
/// so that it agrees with [`chip_class`].
pub fn gpu_family() -> Result<u32, Error> {
    let (class, family) = CLASS.get_or_init(probe);
    class.clone().map(|_| *family)
}

/// Reads the default GPU's family and the chip's name and classifies them.
fn probe() -> (Result<ChipClass, Error>, u32) {
    match crate::gpu::default_gpu_family() {
        Ok((family, gpu_name)) => (classify(family, &chip_name().unwrap_or(gpu_name)), family),
        Err(error) => (Err(error.into()), 0),
    }
}

/// Sets the GPU family this process answers for, in place of the device's,
/// so that a test shows the refusal of a GPU below the floor on a machine
/// that has none. Only a Rust caller reaches it; the C interface and the Go
/// package do not. It acts only before the first [`chip_class`] of the
/// process, and fails after it, naming the answer already in force.
#[doc(hidden)]
pub fn inject_gpu_family_for_tests(family: u32) -> Result<(), Error> {
    let gpu_name = crate::gpu::default_gpu_family().map(|(_, name)| name).unwrap_or_default();
    let answer = classify(family, &chip_name().unwrap_or(gpu_name));
    CLASS.set((answer, family)).map_err(|_| {
        Error::argument(format!(
            "the chip class of this process is already determined ({:?}); a family is injected before the first load",
            CLASS.get().map(|(class, _)| class)
        ))
    })
}

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;
}

/// The sysctl name of the CPU's brand string, `Apple M2 Max` on the
/// reference machine.
const BRAND_STRING: &CStr = c"machdep.cpu.brand_string";

/// The chip's name from `machdep.cpu.brand_string`; `None` where the sysctl
/// cannot be read or holds no text.
#[must_use]
pub fn chip_name() -> Option<String> {
    let mut length: usize = 0;
    // SAFETY: a size query: no buffer is passed and nothing is written.
    let status =
        unsafe { sysctlbyname(BRAND_STRING.as_ptr(), std::ptr::null_mut(), &raw mut length, std::ptr::null_mut(), 0) };
    if status != 0 || length == 0 {
        return None;
    }
    let mut bytes = vec![0u8; length];
    // SAFETY: a read into a buffer of `length` bytes, the size the query
    // above reported; the sysctl writes at most that many.
    let status = unsafe {
        sysctlbyname(
            BRAND_STRING.as_ptr(),
            bytes.as_mut_ptr().cast::<c_void>(),
            &raw mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return None;
    }
    bytes.truncate(length);
    let text = CStr::from_bytes_until_nul(&bytes)
        .map_or_else(|_| String::from_utf8_lossy(&bytes).into_owned(), |text| text.to_string_lossy().into_owned());
    let text = text.trim().to_string();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_partition_has_no_gap_and_no_overlap() {
        for family in 0..64 {
            let answer = classify(family, "a chip");
            match family {
                0..=7 => assert_eq!(answer.expect_err("below the floor").code(), Code::Unsupported),
                8 => assert_eq!(answer, Ok(ChipClass::M2)),
                _ => assert_eq!(answer, Ok(ChipClass::M3)),
            }
        }
        assert_eq!(classify(u32::MAX, "a chip"), Ok(ChipClass::M3));
    }

    #[test]
    fn the_class_numbers_and_names_are_fixed() {
        assert_eq!((ChipClass::M2.number(), ChipClass::M2.name()), (1, "m2"));
        assert_eq!((ChipClass::M3.number(), ChipClass::M3.name()), (2, "m3"));
    }
}
