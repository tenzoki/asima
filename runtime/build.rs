//! Compiles the Objective-C Metal host module with the system clang and links
//! it, with the frameworks it needs, into every crate that uses this library;
//! and bakes the build's identity into the library for `asima_version` and
//! `asima_build` of the C interface (plan step 31).
//!
//! The build uses the standard library only: clang is called through
//! `std::process`, the object is archived with `ar`, and no build crate stands
//! between cargo and the compiler. The deployment target is read from
//! `MACOSX_DEPLOYMENT_TARGET`, which `.cargo/config.toml` sets to macOS 15 for
//! rustc and for this script alike.
//!
//! # The build identity
//!
//! The harness records the runtime build as asima's project version, so
//! that a closeness record and a result record of the same build can be
//! joined (`bench/harness/adapters/asima.py`). The script asks git, from the
//! workspace root, for `HEAD` and for whether the library's inputs (the
//! paths of [`LIBRARY_INPUTS`]) differ from it, untracked files included,
//! and sets:
//!
//! - `ASIMA_BUILD_COMMIT`: the full commit, or `unknown` outside a git tree
//!   or without git;
//! - `ASIMA_BUILD_ID`: the first twelve characters of the commit, with
//!   `.dirty` appended when the inputs differ, the build-metadata part of
//!   the version string `<crate version>+<build id>`;
//! - `ASIMA_BUILD_DESCRIPTION`: the commit, the tree state, the profile and
//!   the deployment target in words.
//!
//! The git calls run with `GIT_OPTIONAL_LOCKS=0`, so they never take the
//! index lock and a build never races a commit. The script reruns when a
//! library input, `.git/HEAD` or the branch it names changes, so the baked
//! identity follows the tree; the Objective-C compile inside it is skipped
//! while the object is newer than its source and header.
//!
//! # The experiment build
//!
//! With the cargo feature `mlx-experiment` (plan
//! `261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md`,
//! step 2) the script also links the archives `bench/tools/build_mlxc.sh`
//! built: [`MLXC_ARCHIVES`] from the directory `ASIMA_MLXC_DIR` names, by
//! default `bench/vendor/mlx-c/build` under the workspace root, plus the
//! frameworks and libraries their undefined symbols need. Those were read off
//! the archives with `nm -g -u` on 2026-11-14 and matched against the SDK's
//! stubs, not copied from the wheel's `otool -L`: Metal (`MTLCreateSystemDefaultDevice`
//! and 31 more), Foundation (the `NS*` error keys, 20), Accelerate (`cblas_sgemm`
//! and the `simd_*` math, 27), libc++ with libc++abi (274), libobjc (4) and
//! libSystem; `QuartzCore`, which the wheel's dynamic library links, is needed by
//! no symbol of the static archives and is not linked. The archives are linked
//! with the `-bundle` modifier, so `libasima.a` keeps holding the build's own
//! objects only and a consumer of the experiment build names them itself
//! (`go/asima/link_mlx.go`, the `examples` target under `FEATURES`); the
//! `native-static-libs` line says so, which is what makes
//! `make audit-own-code` fail on the experiment build by construction. The
//! shipped build without the feature emits none of these lines.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const HOST_SOURCE: &str = "gpu/host/metal_host.m";
const HOST_HEADER: &str = "gpu/host/metal_host.h";
const ARCHIVE_NAME: &str = "metal_host";

/// The archives of the mlx-c build, by the names `-l` takes, each a static
/// library in `ASIMA_MLXC_DIR`: the C wrapper, MLX itself, the distributed
/// backend `libmlx.a` has seven undefined symbols from, and MLX's GGUF loader,
/// which its build leaves as an archive of its own (the build record
/// `bench/results/mlxc-build/20261114T140400Z.json`).
const MLXC_ARCHIVES: &[&str] = &["mlxc", "mlx", "jaccl", "gguflib"];
/// The default of `ASIMA_MLXC_DIR`, relative to the workspace root.
const MLXC_DEFAULT_DIR: &str = "bench/vendor/mlx-c/build";
/// The pre-built shader library beside the archives, whose absolute path MLX
/// compiled into `libmlx.a` as `METAL_PATH`; a change to it reruns the script
/// as a change to an archive does.
const MLXC_METALLIB: &str = "mlx.metallib";

/// What goes into the library, relative to the workspace root: the paths
/// whose change makes the tree dirty for the build identity and reruns
/// this script.
const LIBRARY_INPUTS: &[&str] = &[
    "runtime/src",
    "runtime/gpu",
    "runtime/include",
    "runtime/build.rs",
    "runtime/Cargo.toml",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".cargo",
];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let workspace = manifest_dir.parent().expect("the crate lies in the workspace").to_path_buf();
    let source = manifest_dir.join(HOST_SOURCE);
    let header = manifest_dir.join(HOST_HEADER);
    for input in LIBRARY_INPUTS {
        println!("cargo:rerun-if-changed={}", workspace.join(input).display());
    }
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

    let deployment_target = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "15.0".to_string());
    let object = out_dir.join("metal_host.o");
    let archive = out_dir.join(format!("lib{ARCHIVE_NAME}.a"));

    if !up_to_date(&object, &[&source, &header]) || !archive.exists() {
        compile(&source, &object, &deployment_target);
        archive_object(&object, &archive);
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={ARCHIVE_NAME}");
    // ARC's retain and release calls live in libobjc; the frameworks are the
    // ones the module imports.
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");

    if env::var_os("CARGO_FEATURE_MLX_EXPERIMENT").is_some() {
        link_mlxc(&workspace);
    }

    build_identity(&workspace, &deployment_target);
}

/// Emits the link line of the experiment build: the mlx-c archives from
/// `ASIMA_MLXC_DIR` and what their undefined symbols need beyond the
/// frameworks the shipped build links already (the module header says how
/// the list was read). Fails the build when an archive is missing, naming
/// the directory and the target that builds it, rather than leaving the
/// linker to report an unknown library.
fn link_mlxc(workspace: &Path) {
    println!("cargo:rerun-if-env-changed=ASIMA_MLXC_DIR");
    let directory = env::var_os("ASIMA_MLXC_DIR").map_or_else(|| workspace.join(MLXC_DEFAULT_DIR), PathBuf::from);
    for name in MLXC_ARCHIVES {
        let archive = directory.join(format!("lib{name}.a"));
        println!("cargo:rerun-if-changed={}", archive.display());
        assert!(
            archive.is_file(),
            "the feature mlx-experiment needs {} (run `make mlxc`, or point ASIMA_MLXC_DIR at the directory holding the mlx-c archives)",
            archive.display()
        );
    }
    println!("cargo:rerun-if-changed={}", directory.join(MLXC_METALLIB).display());
    println!("cargo:rustc-link-search=native={}", directory.display());
    for name in MLXC_ARCHIVES {
        println!("cargo:rustc-link-lib=static:-bundle={name}");
    }
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=dylib=c++");
}

/// Whether `target` exists and is at least as new as every input.
fn up_to_date(target: &Path, inputs: &[&Path]) -> bool {
    let Ok(target_time) = fs::metadata(target).and_then(|metadata| metadata.modified()) else {
        return false;
    };
    inputs
        .iter()
        .all(|input| fs::metadata(input).and_then(|metadata| metadata.modified()).is_ok_and(|time| time <= target_time))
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
        fs::remove_file(archive).unwrap_or_else(|error| panic!("cannot remove {}: {error}", archive.display()));
    }
    let status = Command::new("ar")
        .arg("rcs")
        .arg(archive)
        .arg(object)
        .status()
        .unwrap_or_else(|error| panic!("ar could not be run: {error}"));
    assert!(status.success(), "ar failed on {}: {status}", object.display());
}

/// Runs git in the workspace without taking any lock; the trimmed standard
/// output on success, `None` when git is missing, the tree is no repository
/// or the command failed.
fn git(workspace: &Path, arguments: &[&str]) -> Option<String> {
    let output =
        Command::new("git").args(arguments).current_dir(workspace).env("GIT_OPTIONAL_LOCKS", "0").output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The commit `HEAD` names and whether the library inputs differ from it:
/// `None` where git cannot say.
fn tree_state(workspace: &Path) -> (Option<String>, Option<bool>) {
    let commit = git(workspace, &["rev-parse", "HEAD"]).filter(|hash| hash.len() == 40);
    if commit.is_none() {
        return (None, None);
    }
    let mut arguments = vec!["status", "--porcelain=v1", "--untracked-files=all", "--ignored=no", "--"];
    arguments.extend(LIBRARY_INPUTS);
    let dirty = git(workspace, &arguments).map(|status| !status.is_empty());
    (commit, dirty)
}

/// Declares the git files whose change moves `HEAD`, so that the identity
/// is rebuilt after a commit or a checkout.
fn watch_head(workspace: &Path) {
    let dot_git = workspace.join(".git");
    if !dot_git.is_dir() {
        // A work tree or a tarball: the file, if any, is the whole pointer.
        if dot_git.exists() {
            println!("cargo:rerun-if-changed={}", dot_git.display());
        }
        return;
    }
    let head = dot_git.join("HEAD");
    println!("cargo:rerun-if-changed={}", head.display());
    if let Ok(text) = fs::read_to_string(&head)
        && let Some(reference) = text.trim().strip_prefix("ref: ")
    {
        let target = dot_git.join(reference);
        if target.exists() {
            println!("cargo:rerun-if-changed={}", target.display());
        }
    }
    let packed = dot_git.join("packed-refs");
    if packed.exists() {
        println!("cargo:rerun-if-changed={}", packed.display());
    }
}

fn build_identity(workspace: &Path, deployment_target: &str) {
    watch_head(workspace);
    let (commit, dirty) = tree_state(workspace);
    let profile = env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let commit_text = commit.clone().unwrap_or_else(|| "unknown".to_string());
    let build_id = match (&commit, dirty) {
        (Some(hash), Some(true)) => format!("{}.dirty", &hash[..12]),
        (Some(hash), _) => hash[..12].to_string(),
        (None, _) => "unknown".to_string(),
    };
    let tree = match (&commit, dirty) {
        (None, _) => "no git commit known",
        (_, Some(true)) => "the library's inputs differ from the commit",
        (_, Some(false)) => "the library's inputs are those of the commit",
        (_, None) => "whether the inputs differ from the commit is unknown",
    };
    let description =
        format!("commit {commit_text}; {tree}; profile {profile}; deployment target macOS {deployment_target}");
    println!("cargo:rustc-env=ASIMA_BUILD_COMMIT={commit_text}");
    println!("cargo:rustc-env=ASIMA_BUILD_ID={build_id}");
    println!("cargo:rustc-env=ASIMA_BUILD_DESCRIPTION={description}");
}
