//! The GPU self-test: every function of the Metal host module runs once on the
//! device, through the safe interface of `asirl::gpu`. It needs a GPU of the
//! Apple7 family or later and no model.

use std::alloc::{Layout, alloc_zeroed, dealloc};

use asirl::gpu::{Buffer, Constant, Device, Library, SELFTEST_SOURCE, page_size};

const FILL_STRIDE: u32 = 7;
const WORDS_PER_THREAD: u32 = 64;
const THREADGROUP: u32 = 256;

fn device() -> Device {
    Device::open().expect("a Metal device of the Apple7 family or later")
}

/// Runs `fill_u32` over `buffer`: word i becomes base + i * `FILL_STRIDE`.
fn fill(device: &Device, library: &Library, buffer: &Buffer, base: u32) -> f64 {
    let count = u32::try_from(buffer.len() / 4).expect("the word count fits u32");
    let pipeline = library.pipeline("fill_u32", &[Constant::U32(0, FILL_STRIDE)]).expect("fill_u32 pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    pass.set_pipeline(pipeline).expect("set_pipeline");
    pass.set_buffer(0, buffer, 0).expect("set_buffer");
    pass.set_bytes(1, &base).expect("set_bytes base");
    pass.set_bytes(2, &count).expect("set_bytes count");
    pass.dispatch_threads((count, 1, 1), (THREADGROUP, 1, 1)).expect("dispatch");
    pass.commit().expect("commit").wait().expect("the fill pass completes")
}

/// Runs `sum_u32` over `buffer` and returns the wrapping sum of its words.
fn gpu_sum(device: &Device, library: &Library, buffer: &Buffer) -> u32 {
    let count = u32::try_from(buffer.len() / 4).expect("the word count fits u32");
    let threads = count.div_ceil(WORDS_PER_THREAD).max(1);
    let partials = device.new_buffer(threads as usize * 4).expect("a buffer for the partial sums");
    let pipeline = library.pipeline("sum_u32", &[Constant::U32(1, WORDS_PER_THREAD)]).expect("sum_u32 pipeline");
    let mut pass = device.begin_pass().expect("a pass");
    pass.set_pipeline(pipeline).expect("set_pipeline");
    pass.set_buffer(0, buffer, 0).expect("set_buffer data");
    pass.set_buffer(1, &partials, 0).expect("set_buffer partials");
    pass.set_bytes(2, &count).expect("set_bytes count");
    pass.dispatch_threads((threads, 1, 1), (THREADGROUP.min(threads), 1, 1)).expect("dispatch");
    pass.commit().expect("commit").wait().expect("the sum pass completes");
    // SAFETY: the pass that wrote the partials has completed.
    let bytes = unsafe { partials.bytes() };
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
        .fold(0, u32::wrapping_add)
}

fn cpu_sum(bytes: &[u8]) -> u32 {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes")))
        .fold(0, u32::wrapping_add)
}

#[test]
fn the_device_opens_and_names_an_apple_family() {
    let device = device();
    let name = device.name();
    let family = device.gpu_family();
    println!("device: {name}, Apple{family} family, page size {}", page_size());
    assert!(!name.is_empty());
    assert!(family >= 7, "the host module admits the Apple7 family and later only, got {family}");
    assert!(page_size().is_power_of_two());
}

#[test]
fn a_kernel_fills_a_buffer_and_another_sums_it() {
    let device = device();
    let library = device.compile(SELFTEST_SOURCE).expect("the self-test shaders compile");
    let words: u32 = 1_000_003; // not a multiple of the threadgroup, so the grid's tail is exercised
    let buffer = device.new_buffer(words as usize * 4).expect("a buffer");
    let base = 0x1234_5678;

    let gpu_seconds = fill(&device, &library, &buffer, base);
    assert!(gpu_seconds >= 0.0, "GPU time of the fill pass: {gpu_seconds}");

    // SAFETY: the fill pass has completed and no other pass runs.
    let bytes = unsafe { buffer.bytes() };
    let expected: u32 =
        (0..words).fold(0u32, |sum, i| sum.wrapping_add(base.wrapping_add(i.wrapping_mul(FILL_STRIDE))));
    assert_eq!(cpu_sum(bytes), expected, "the CPU reads what the fill kernel wrote");
    let last = u32::from_ne_bytes(bytes[bytes.len() - 4..].try_into().expect("four bytes"));
    assert_eq!(last, base.wrapping_add((words - 1).wrapping_mul(FILL_STRIDE)));

    assert_eq!(gpu_sum(&device, &library, &buffer), expected, "the sum kernel reads every word");
}

#[test]
fn page_aligned_memory_is_wrapped_without_a_copy() {
    let device = device();
    let library = device.compile(SELFTEST_SOURCE).expect("the self-test shaders compile");
    let page = page_size();
    let length = 16 * page;
    let layout = Layout::from_size_align(length, page).expect("a page-aligned layout");
    // SAFETY: the layout has a non-zero size.
    let memory = unsafe { alloc_zeroed(layout) };
    assert!(!memory.is_null());
    // SAFETY: the allocation is ours, zeroed, `length` bytes long and page
    // aligned, so the word cast holds.
    #[allow(clippy::cast_ptr_alignment)]
    let words = unsafe { std::slice::from_raw_parts_mut(memory.cast::<u32>(), length / 4) };
    for (i, word) in words.iter_mut().enumerate() {
        *word = (i as u32).wrapping_mul(2_654_435_761);
    }
    let expected = words.iter().fold(0u32, |sum, word| sum.wrapping_add(*word));

    // SAFETY: the memory outlives the buffer, which is dropped before `dealloc`.
    let buffer = unsafe { device.wrap_buffer(memory, length) }.expect("Metal wraps page-aligned memory");
    assert_eq!(buffer.len(), length);
    assert_eq!(buffer.contents(), memory, "a wrapped buffer shares the caller's memory");
    assert_eq!(gpu_sum(&device, &library, &buffer), expected, "the GPU reads the wrapped memory");

    fill(&device, &library, &buffer, 1);
    assert_eq!(words[5], 1 + 5 * FILL_STRIDE, "the GPU writes through the wrapped buffer");

    drop(buffer);
    // SAFETY: the buffer that referenced the memory is gone.
    unsafe { dealloc(memory, layout) };
}

#[test]
fn misaligned_memory_is_refused_with_a_message() {
    let device = device();
    let mut vector = vec![0u8; 3 * page_size()];
    let misaligned = vector.as_mut_ptr().wrapping_add(1);
    // SAFETY: the call fails before Metal sees the memory; the vector outlives it anyway.
    let error = unsafe { device.wrap_buffer(misaligned, page_size()) }.expect_err("a misaligned wrap fails");
    assert!(error.to_string().contains("not page aligned"), "{error}");
}

#[test]
fn a_shader_that_does_not_compile_reports_the_compiler_message() {
    let device = device();
    let error = device.compile("kernel void broken( { }").expect_err("the source is wrong");
    let text = error.to_string();
    assert!(text.starts_with("the shader source did not compile"), "{text}");
    assert!(text.contains("error"), "the compiler's message is carried: {text}");
}

#[test]
fn an_unknown_function_is_an_error_and_a_cached_pipeline_is_the_same_handle() {
    let device = device();
    let library = device.compile(SELFTEST_SOURCE).expect("the self-test shaders compile");
    let error = library.pipeline("no_such_kernel", &[]).expect_err("the function does not exist");
    assert!(error.to_string().contains("no_such_kernel"), "{error}");

    let constants = [Constant::U32(0, 3)];
    let first = library.pipeline("fill_u32", &constants).expect("fill_u32 pipeline");
    let second = library.pipeline("fill_u32", &constants).expect("fill_u32 pipeline again");
    assert!(first.max_threads_per_threadgroup() >= THREADGROUP);
    assert!(first.thread_execution_width() >= 1);
    assert_eq!(first.max_threads_per_threadgroup(), second.max_threads_per_threadgroup());
    let other = library.pipeline("fill_u32", &[Constant::U32(0, 4)]).expect("fill_u32 with another constant");
    assert_eq!(other.thread_execution_width(), first.thread_execution_width());
}

#[test]
fn set_bytes_refuses_more_than_metal_takes_inline() {
    let device = device();
    let mut pass = device.begin_pass().expect("a pass");
    let too_large = [0u8; asirl::gpu::MAX_INLINE_BYTES + 1];
    let error = pass.set_bytes(0, &too_large).expect_err("too many bytes");
    assert!(error.to_string().contains("exceed"), "{error}");
    // Dropping an uncommitted pass ends its encoder; nothing hangs.
}

#[test]
fn an_empty_committed_pass_completes() {
    let device = device();
    let pass = device.begin_pass().expect("a pass");
    let gpu_seconds = pass.commit().expect("commit").wait().expect("an empty pass completes");
    assert!(gpu_seconds >= 0.0);
}
