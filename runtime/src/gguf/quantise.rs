//! One tensor quantised into a GGUF data section by `ggml.h`'s
//! `ggml_quantize_chunk` (layer plan `261115-1524-…`, step 22): the call the
//! user's quantisation ruling names for `Q8_0`, `Q5_K` and `Q6_K`, with asirl's
//! own recipe choosing the type (`crate::gguf::recipe`).
//!
//! # Rows in tasks, written in order
//!
//! [`write_quantised`] never holds a tensor whole. It walks the tensor's rows
//! in rounds; a round hands each of up to [`threads`] tasks a run of at most
//! [`TASK_ELEMENTS`] elements' worth of whole rows, each task widens its rows
//! to float32 through the caller's `fill` and quantises them into its own
//! piece of the round's output, and the round's output is written to the
//! sink in row order before the next round starts. `ggml_quantize_chunk`
//! quantises every row by itself (without an importance matrix, the
//! reference row quantiser of the type), so the bytes do not depend on how
//! the rows are cut into tasks; the test of `runtime/tests/gguf.rs` compares
//! them with `llama-quantize`'s.
//!
//! A type `ggml_quantize_requires_imatrix` names is refused before the first
//! row, and every type's row size is held to `ggml_row_size` before the
//! first row, so asirl's block table ([`GgmlType::block`]) and ggml's cannot
//! disagree in silence.

use std::ffi::c_void;
use std::io::Write;

use super::{GgmlType, write_error};
use crate::error::Error;
use crate::llama::ffi;

/// What writes row `row` of a tensor as float32 into `out`, `columns` long.
pub type Fill<'a> = dyn Fn(usize, &mut [f32]) -> Result<(), Error> + Sync + 'a;

/// The float32 elements one task widens and quantises at a time: 1 Mi
/// elements, 4 MiB, rounded down to whole rows (at least one).
pub const TASK_ELEMENTS: usize = 1 << 20;

/// The tasks of one round: the machine's parallelism, at most 16.
#[must_use]
pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(16)
}

/// The bytes the quantising writer holds at once beside the source mapping
/// (module header): per task its float32 rows, and the round's output, at
/// most two bytes per element for every type it writes.
#[must_use]
pub fn buffer_bytes() -> u64 {
    (threads() * TASK_ELEMENTS) as u64 * (4 + 2)
}

/// The bytes of one row of `columns` elements in `ty`, asirl's table held to
/// ggml's (module header).
pub fn row_bytes(ty: GgmlType, columns: usize) -> Result<usize, Error> {
    let (per_block, block_bytes) = ty.block();
    let columns64 = columns as u64;
    if !columns64.is_multiple_of(per_block) {
        return Err(Error::format(format!(
            "a row of {columns} elements is no whole number of {} blocks of {per_block}",
            ty.name()
        )));
    }
    let ours = usize::try_from(columns64 / per_block * block_bytes)
        .map_err(|_| Error::format("a row's bytes exceed the address space"))?;
    let columns_i64 = i64::try_from(columns).map_err(|_| Error::format("a row of more than 2^63 elements"))?;
    // SAFETY: a pure function of a type number and a count.
    let ggml = unsafe { ffi::ggml_row_size(ty.id().cast_signed(), columns_i64) };
    if ggml != ours {
        return Err(Error::internal(format!(
            "a row of {columns} elements of {} takes {ours} bytes by asirl's table and {ggml} by ggml_row_size",
            ty.name()
        )));
    }
    Ok(ours)
}

/// Writes a tensor of `rows` rows of `columns` elements as `ty` into `sink`
/// (module header): `fill(row, out)` writes row `row` as float32 into `out`,
/// `columns` long. `ty` must be a quantised type.
pub fn write_quantised(
    ty: GgmlType,
    rows: usize,
    columns: usize,
    fill: &Fill<'_>,
    sink: &mut dyn Write,
) -> Result<(), Error> {
    if matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
        return Err(Error::internal(format!("{} is no quantised type", ty.name())));
    }
    let type_id = ty.id().cast_signed();
    // SAFETY: a pure function of a type number.
    if unsafe { ffi::ggml_quantize_requires_imatrix(type_id) } {
        return Err(Error::unsupported(format!(
            "{} needs an importance matrix, and asirl quantises without one",
            ty.name()
        )));
    }
    let row_len = row_bytes(ty, columns)?;
    let task_rows = (TASK_ELEMENTS / columns.max(1)).max(1);
    let tasks = threads();
    let round_rows = task_rows * tasks;
    let columns_i64 = i64::try_from(columns).map_err(|_| Error::format("a row of more than 2^63 elements"))?;
    let mut output = vec![0u8; round_rows.min(rows) * row_len];
    let mut first = 0usize;
    while first < rows {
        let count = round_rows.min(rows - first);
        let out = &mut output[..count * row_len];
        let results: Vec<Result<(), Error>> = std::thread::scope(|scope| {
            let handles: Vec<_> = out
                .chunks_mut(task_rows * row_len)
                .enumerate()
                .map(|(task, piece)| {
                    let start = first + task * task_rows;
                    let n = piece.len() / row_len;
                    scope.spawn(move || -> Result<(), Error> {
                        let mut values = vec![0f32; n * columns];
                        for (offset, row) in values.chunks_exact_mut(columns).enumerate() {
                            fill(start + offset, row)?;
                        }
                        let nrows = i64::try_from(n).map_err(|_| Error::internal("a task of more than 2^63 rows"))?;
                        // SAFETY: `values` holds `n` rows of `columns`
                        // float32 values and `piece` the `n` rows' bytes in
                        // `ty`, which `row_bytes` held to ggml's; no
                        // importance matrix is passed, and the type needs
                        // none (checked above).
                        let written = unsafe {
                            ffi::ggml_quantize_chunk(
                                type_id,
                                values.as_ptr(),
                                piece.as_mut_ptr().cast::<c_void>(),
                                0,
                                nrows,
                                columns_i64,
                                std::ptr::null(),
                            )
                        };
                        if written != piece.len() {
                            return Err(Error::internal(format!(
                                "ggml_quantize_chunk wrote {written} bytes for {n} rows of {}, which take {}",
                                ty.name(),
                                piece.len()
                            )));
                        }
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or_else(|_| Err(Error::internal("a quantising task panicked"))))
                .collect()
        });
        for result in results {
            result?;
        }
        sink.write_all(out).map_err(write_error)?;
        first += count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asirls_row_sizes_are_ggmls() {
        for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::F16, GgmlType::F32] {
            assert!(row_bytes(ty, 5120).is_ok(), "{}", ty.name());
        }
        assert!(row_bytes(GgmlType::Q5K, 100).is_err());
    }

    #[test]
    fn q8_0_of_known_rows_and_the_cut_into_tasks_changes_no_byte() {
        // One block of 32: the values 0..32 scaled to the largest, 31, so
        // the scale is 31/127 and the codes are round(127 i / 31).
        let fill = |row: usize, out: &mut [f32]| -> Result<(), Error> {
            for (index, value) in out.iter_mut().enumerate() {
                *value = (index as f32) * if row.is_multiple_of(2) { 1.0 } else { -1.0 };
            }
            Ok(())
        };
        let mut bytes = Vec::new();
        write_quantised(GgmlType::Q8_0, 3, 32, &fill, &mut bytes).unwrap();
        assert_eq!(bytes.len(), 3 * 34);
        let scale = crate::gguf::f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        assert!((scale - 31.0 / 127.0).abs() < 1e-3, "{scale}");
        assert_eq!(i8::from_le_bytes([bytes[2 + 31]]), 127);
        assert_eq!(i8::from_le_bytes([bytes[34 + 2 + 31]]), -127);
        // A wider tensor quantised row by row gives the same bytes as in one call.
        let wide = |row: usize, out: &mut [f32]| -> Result<(), Error> {
            for (index, value) in out.iter_mut().enumerate() {
                *value = ((row * 7919 + index * 104_729) % 1000) as f32 / 37.0 - 13.0;
            }
            Ok(())
        };
        let mut whole = Vec::new();
        write_quantised(GgmlType::Q5K, 9, 512, &wide, &mut whole).unwrap();
        let mut by_row = Vec::new();
        for row in 0..9 {
            let one = |_: usize, out: &mut [f32]| wide(row, out);
            write_quantised(GgmlType::Q5K, 1, 512, &one, &mut by_row).unwrap();
        }
        assert_eq!(whole, by_row);
    }
}
