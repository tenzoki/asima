//! The GPU floor and the chip class (`runtime/src/device.rs`; step 29 of
//! the plan `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1`).
//!
//! - [`classify`] over the family values 1, 7, 8, 9 and 10: below 8 the
//!   refusal names the chip and the floor, 8 is the M2 class, 9 and 10 the
//!   M3 class.
//! - On the device, the class is the one its family implies, and on the
//!   reference machine, an M2 Max, it is `M2`.
//! - A refused load leaves the process running. No Mac below the M2 was
//!   at hand, so the family is injected through
//!   [`asirl::device::inject_gpu_family_for_tests`], which acts once per
//!   process before the first load: [`each_case_runs_in_its_own_process`]
//!   starts this test binary once per case with that case's ignored test
//!   alone and the variable [`CASE_VARIABLE`] naming it. The parent checks
//!   that the child ran to its end and exited normally, which a refusal
//!   that ended the process would not allow. Nothing here was run on an
//!   M1.

use std::ffi::{CStr, CString};
use std::path::Path;
use std::process::Command;
use std::ptr;

use asirl::Code;
use asirl::capi::{
    ASIRL_CHIP_CLASS_M2, ASIRL_CHIP_CLASS_M3, asirl_device_chip_class, asirl_error, asirl_error_code, asirl_error_free,
    asirl_error_message, asirl_model, asirl_model_load,
};
use asirl::device::{ChipClass, FLOOR_FAMILY, M3_FAMILY, chip_class, chip_name, classify};
use asirl::gpu::{Device, default_gpu_family};
use asirl::model::{LoadOptions, Model};

/// The variable that names the case a child process runs.
const CASE_VARIABLE: &str = "ASIRL_DEVICE_CASE";
/// The cases, by the names of their tests.
const CASES: [&str; 2] = [
    "case_i_a_load_below_the_floor_is_refused_and_the_process_keeps_running",
    "case_ii_a_family_above_apple8_is_the_m3_class",
];
/// The line a child prints after its last check, which the parent looks for.
const RAN_TO_THE_END: &str = "the case ran to its end";
/// A directory that holds no model: a load that reads a file first would
/// fail on it with `Code::Io`, so `Code::Unsupported` shows that the floor
/// ran before any file was read.
const NO_MODEL: &str = "/nowhere/asirl-device-test";

/// The floor's text for `chip` at `family`, as `classify` writes it.
fn refusal(chip: &str, family: u32) -> String {
    format!("the chip {chip} (GPU family Apple{family}) is below asirl's floor, the M2 (GPU family Apple8)")
}

#[test]
fn classify_refuses_below_apple8_naming_the_chip_and_the_floor_and_classes_the_rest() {
    for family in [1, 7] {
        let error = classify(family, "Apple M1").expect_err("below the floor");
        assert_eq!(error.code(), Code::Unsupported, "{error}");
        assert_eq!(error.to_string(), refusal("Apple M1", family));
        println!("family {family}: {error}");
    }
    assert_eq!(classify(8, "Apple M2 Max"), Ok(ChipClass::M2));
    assert_eq!(classify(9, "Apple M3 Max"), Ok(ChipClass::M3));
    assert_eq!(classify(10, "Apple M5"), Ok(ChipClass::M3));
    assert_eq!((FLOOR_FAMILY, M3_FAMILY), (8, 9));
}

#[test]
fn on_the_device_the_class_is_the_one_its_family_implies() {
    let (family, gpu_name) = default_gpu_family().expect("a Metal device");
    let chip = chip_name().expect("machdep.cpu.brand_string names the chip");
    let class = chip_class().expect("the device is at or above the floor");
    println!("device: chip {chip}, GPU {gpu_name}, GPU family Apple{family}, chip class {}", class.name());
    assert_eq!(Ok(class), classify(family, &chip), "the class follows the family");
    if chip == "Apple M2 Max" {
        assert_eq!(family, 8, "the M2 Max's GPU is of the Apple8 family");
        assert_eq!(class, ChipClass::M2);
    }
    // The C interface answers the same class.
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: a valid pointer to write.
    let number = unsafe { asirl_device_chip_class(&raw mut error) };
    assert!(error.is_null());
    assert_eq!(number, class.number());
    assert!(number == ASIRL_CHIP_CLASS_M2 || number == ASIRL_CHIP_CLASS_M3);
}

#[test]
fn each_case_runs_in_its_own_process() {
    let executable = std::env::current_exe().expect("this test binary");
    for case in CASES {
        let output = Command::new(&executable)
            .args(["--exact", case, "--ignored", "--nocapture", "--test-threads=1"])
            .env(CASE_VARIABLE, case)
            .output()
            .unwrap_or_else(|error| panic!("{case}: the child process could not be started: {error}"));
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!("--- {case}\n{stdout}{stderr}");
        assert!(output.status.success(), "{case} failed in its own process ({})", output.status);
        assert!(stdout.contains("1 passed"), "{case} did not run in its own process");
        assert!(stdout.contains(RAN_TO_THE_END), "{case} did not run to its end");
    }
}

/// Whether this process is the child that runs `case`; otherwise the case
/// says why it returns.
fn is_child(case: &str) -> bool {
    let child = std::env::var(CASE_VARIABLE).is_ok_and(|named| named == case);
    if !child {
        println!("{case}: runs only in its own process, started by each_case_runs_in_its_own_process");
    }
    child
}

/// Loads `dir` through the C interface and returns the code and the message.
fn c_load_failure(dir: &str) -> (i32, String) {
    let dir = CString::new(dir).expect("a C string");
    let mut model: *mut asirl_model = ptr::null_mut();
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: valid pointers for every argument.
    let status = unsafe { asirl_model_load(dir.as_ptr(), ptr::null(), &raw mut model, &raw mut error) };
    assert!(model.is_null(), "a refused load hands out no model");
    assert!(!error.is_null(), "a refused load hands out its error");
    // SAFETY: the error the call handed out, freed once.
    let (code, message) = unsafe {
        let message = CStr::from_ptr(asirl_error_message(error)).to_str().expect("UTF-8").to_owned();
        let code = asirl_error_code(error);
        asirl_error_free(error);
        (code, message)
    };
    assert_eq!(status, code);
    (code, message)
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_i_a_load_below_the_floor_is_refused_and_the_process_keeps_running() {
    if !is_child(CASES[0]) {
        return;
    }
    asirl::device::inject_gpu_family_for_tests(7).expect("the family is injected before the first load");
    let chip = chip_name().expect("machdep.cpu.brand_string names the chip");
    let expected = refusal(&chip, 7);

    // Through the C interface: before the device is opened and before any
    // file is read.
    let (code, message) = c_load_failure(NO_MODEL);
    println!("asirl_model_load: code {code}: {message}");
    assert_eq!(code, Code::Unsupported.number(), "{message}");
    assert_eq!(message, expected);

    // The class query refuses with the same error and answers 0.
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: a valid pointer to write; the error handed out is freed once.
    unsafe {
        assert_eq!(asirl_device_chip_class(&raw mut error), 0);
        assert!(!error.is_null());
        assert_eq!(asirl_error_code(error), Code::Unsupported.number());
        assert_eq!(CStr::from_ptr(asirl_error_message(error)).to_str().expect("UTF-8"), expected);
        asirl_error_free(error);
    }

    // Through the Rust interface with a device already open: the load still
    // refuses first, before it reads a file.
    let device = Device::open().expect("the machine's own GPU opens");
    let error = Model::load(Path::new(NO_MODEL), device, &LoadOptions::default()).expect_err("refused");
    assert_eq!(error.code(), Code::Unsupported, "{error}");
    assert_eq!(error.to_string(), expected);

    // A second injection is refused, naming the answer in force.
    let second = asirl::device::inject_gpu_family_for_tests(9).expect_err("the class is already determined");
    assert_eq!(second.code(), Code::Argument, "{second}");

    println!("{RAN_TO_THE_END}");
}

#[test]
#[ignore = "a case of each_case_runs_in_its_own_process, run in a process of its own"]
fn case_ii_a_family_above_apple8_is_the_m3_class() {
    if !is_child(CASES[1]) {
        return;
    }
    asirl::device::inject_gpu_family_for_tests(9).expect("the family is injected before the first load");
    assert_eq!(chip_class(), Ok(ChipClass::M3));
    let mut error: *mut asirl_error = ptr::null_mut();
    // SAFETY: a valid pointer to write.
    assert_eq!(unsafe { asirl_device_chip_class(&raw mut error) }, ASIRL_CHIP_CLASS_M3);
    assert!(error.is_null());
    // A load past the floor goes on to read its files.
    let (code, message) = c_load_failure(NO_MODEL);
    assert_eq!(code, Code::Io.number(), "{message}");
    println!("{RAN_TO_THE_END}");
}
