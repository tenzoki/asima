//! Compiles the Objective-C Metal host module with the system clang and links
//! it, with the frameworks it needs, into every crate that uses this library.
//!
//! The build uses the standard library only: clang is called through
//! `std::process`, the object is archived with `ar`, and no build crate stands
//! between cargo and the compiler. The deployment target is read from
//! `MACOSX_DEPLOYMENT_TARGET`, which `.cargo/config.toml` sets to macOS 15 for
//! rustc and for this script alike.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const HOST_SOURCE: &str = "gpu/host/metal_host.m";
const HOST_HEADER: &str = "gpu/host/metal_host.h";
const ARCHIVE_NAME: &str = "metal_host";

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let source = manifest_dir.join(HOST_SOURCE);
    let header = manifest_dir.join(HOST_HEADER);
    println!("cargo:rerun-if-changed={}", source.display());
    println!("cargo:rerun-if-changed={}", header.display());
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

    let deployment_target = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".to_string());
    let object = out_dir.join("metal_host.o");
    let archive = out_dir.join(format!("lib{ARCHIVE_NAME}.a"));

    compile(&source, &object, &deployment_target);
    archive_object(&object, &archive);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={ARCHIVE_NAME}");
    // ARC's retain and release calls live in libobjc; the frameworks are the
    // ones the module imports.
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
}

fn compile(source: &Path, object: &Path, deployment_target: &str) {
    let status = Command::new("clang")
        .arg("-c")
        .arg("-x")
        .arg("objective-c")
        .arg("-fobjc-arc")
        .arg("-fobjc-exceptions")
        .arg("-fno-common")
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg(format!("-mmacosx-version-min={deployment_target}"))
        .arg(source)
        .arg("-o")
        .arg(object)
        .status()
        .unwrap_or_else(|error| panic!("clang could not be run: {error}"));
    assert!(status.success(), "clang failed on {}: {status}", source.display());
}

fn archive_object(object: &Path, archive: &Path) {
    // A stale archive would keep an object `ar` appends to.
    if archive.exists() {
        std::fs::remove_file(archive).unwrap_or_else(|error| panic!("cannot remove {}: {error}", archive.display()));
    }
    let status = Command::new("ar")
        .arg("rcs")
        .arg(archive)
        .arg(object)
        .status()
        .unwrap_or_else(|error| panic!("ar could not be run: {error}"));
    assert!(status.success(), "ar failed on {}: {status}", object.display());
}
