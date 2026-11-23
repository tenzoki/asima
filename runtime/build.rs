//! Compiles the Objective-C Metal host module with the system clang and links
//! it, with the frameworks it needs, into every crate that uses this library;
//! links the archives of the mlx-c build that the MLX path runs on and those
//! of the llama.cpp library build that the llama.cpp path runs on; and bakes
//! the build's identity into the library for `asirl_version` and
//! `asirl_build` of the C interface (plan step 31).
//!
//! The build uses the standard library only: clang is called through
//! `std::process`, the object is archived with `ar`, and no build crate stands
//! between cargo and the compiler.
//!
//! # The targets
//!
//! The deployment target is read from `MACOSX_DEPLOYMENT_TARGET`, which
//! `.cargo/config.toml` sets to macOS 27.0 for rustc and for this script
//! alike; where the variable is unset, the script takes the
//! `deployment_target` of `runtime/foreign-libraries.json`, the one value of
//! the target. The CPU target is [`CPU_TARGET`], which the script passes to
//! clang as `-mcpu`; the Rust objects take theirs from the `rustflags` of
//! `.cargo/config.toml`, and the script refuses a build in which the two
//! differ, so the Objective-C object and the Rust objects are compiled for
//! one CPU (spec C8, the M2 floor: apple-m1, the first entry of the list's
//! `cpu_targets`). `make audit-own-code` holds both settings to the list.
//!
//! # The build identity
//!
//! The harness records the runtime build as asirl's project version, so
//! that a closeness record and a result record of the same build can be
//! joined (`bench/harness/adapters/asirl.py`). The script asks git, from the
//! workspace root, for `HEAD` and for whether the library's inputs (the
//! paths of [`LIBRARY_INPUTS`]) differ from it, untracked files included,
//! and sets:
//!
//! - `ASIRL_BUILD_COMMIT`: the full commit, or `unknown` outside a git tree
//!   or without git;
//! - `ASIRL_BUILD_ID`: the first twelve characters of the commit, with
//!   `.dirty` appended when the inputs differ, the build-metadata part of
//!   the version string `<crate version>+<build id>`;
//! - `ASIRL_BUILD_DESCRIPTION`: the commit, the tree state, the profile, the
//!   deployment target and the CPU target in words.
//!
//! The git calls run with `GIT_OPTIONAL_LOCKS=0`, so they never take the
//! index lock and a build never races a commit. The script reruns when a
//! library input, `.git/HEAD` or the branch it names changes, so the baked
//! identity follows the tree; the Objective-C compile inside it is skipped
//! while the object is newer than its source and header.
//!
//! # The mlx-c archives
//!
//! The script links the archives `bench/tools/build_mlxc.sh` built
//! (`make mlxc`): [`MLXC_ARCHIVES`] from the `build_dir` that
//! `runtime/foreign-libraries.json` names for mlx-c, plus the frameworks and
//! libraries their undefined symbols need. Those were read off the archives
//! with `nm -g -u` on 2026-11-14 and matched against the SDK's stubs, not
//! copied from the wheel's `otool -L`: Metal (`MTLCreateSystemDefaultDevice`
//! and 31 more), Foundation (the `NS*` error keys, 20), Accelerate
//! (`cblas_sgemm` and the `simd_*` math, 27), libc++ with libc++abi (274),
//! libobjc (4) and libSystem; `QuartzCore`, which the wheel's dynamic library
//! links, is needed by no symbol of the static archives and is not linked. A
//! missing archive fails the build, naming it and `make mlxc`. The archives
//! are linked with the `-bundle` modifier, so `libasirl.a` keeps holding the
//! build's own objects only and a consumer names the archives itself
//! (`go/asirl/asirl.go`, the `examples` target): the `native-static-libs`
//! line says so, and `make audit-own-code` admits each by its listed name.
//! MLX's shader library `mlx.metallib` is not linked: the caller places it,
//! and the MLX path names its location to MLX before the first GPU
//! operation (`crate::mlx`, `# The shader library`).
//!
//! # The llama.cpp archives
//!
//! The script links the archives `bench/tools/build_llamacpp.sh` installed
//! for the library build (`make llamacpp`, rebuilt at the M2 baseline by
//! step 28 of the layer plan): [`LLAMACPP_ARCHIVES`] from the `build_dir`
//! the list names for llama.cpp, with the same `-bundle` modifier. Their
//! undefined symbols, read with `nm -g -u` on 2026-11-18, need nothing
//! beyond what is linked already: Metal (`MTLCreateSystemDefaultDevice`,
//! `MTLCopyAllDevices` and the `MTL*` classes), Foundation (`NSString`,
//! `NSURL`, `NSLock` and four more classes), Accelerate (`cblas_sgemm` of
//! `libggml-blas.a`), libobjc, libc++ and libSystem (libdispatch and pthread
//! among it). The Metal shaders are embedded in `libggml-metal.a`
//! (`GGML_METAL_EMBED_LIBRARY`), so no shader file is placed. One symbol is
//! defined by an archive of each project: `gguf_get_key`, in mlx-c's
//! `libgguflib.a` (gguflib.c.o) and in `libggml-base.a` (gguf.cpp.o), two
//! different functions under one C name. The archive order below does not
//! decide which one a caller binds: both definitions are strong, so a link
//! that loads both members fails, and each caller (MLX's GGUF loader, three
//! members of `libllama.a`) references a symbol only its own project's
//! member defines, so loading a caller loads its own definition. The list's
//! `duplicate_symbols` names the callers and their bindings, and `make
//! audit-own-code` shows them from the archives and fails on a duplicate the
//! list does not name. The own code calls the llama.cpp loader and not
//! MLX's (`mlx_load_gguf`), so a link of the runtime loads ggml's member
//! only; a later step that calls both loaders fails to link with a
//! duplicate symbol rather than binding one project to the other's
//! function. A missing archive fails the build, naming it and `make
//! llamacpp`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const HOST_SOURCE: &str = "gpu/host/metal_host.m";
const HOST_HEADER: &str = "gpu/host/metal_host.h";
const ARCHIVE_NAME: &str = "metal_host";

/// The archives of the mlx-c build, by the names `-l` takes, each a static
/// library in the build directory of the list: the C wrapper, MLX itself,
/// the distributed backend `libmlx.a` has seven undefined symbols from, and
/// MLX's GGUF loader, which its build leaves as an archive of its own (the
/// build records under `bench/results/mlxc-build/`).
const MLXC_ARCHIVES: &[&str] = &["mlxc", "mlx", "jaccl", "gguflib"];
/// The archives of the llama.cpp library build, by the names `-l` takes, each
/// a static library in the build directory of the list (module header,
/// `# The llama.cpp archives`).
const LLAMACPP_ARCHIVES: &[&str] = &["llama", "ggml", "ggml-base", "ggml-cpu", "ggml-blas", "ggml-metal"];
/// The list of admitted foreign archives, relative to the workspace root.
const FOREIGN_LIST: &str = "runtime/foreign-libraries.json";
/// The CPU target of the own objects (module header, `# The targets`); the
/// `target-cpu` of `.cargo/config.toml` names the same.
const CPU_TARGET: &str = "apple-m1";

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
    "runtime/foreign-libraries.json",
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
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");

    let list_path = workspace.join(FOREIGN_LIST);
    let list =
        fs::read_to_string(&list_path).unwrap_or_else(|error| panic!("cannot read {}: {error}", list_path.display()));
    let deployment_target = env::var("MACOSX_DEPLOYMENT_TARGET")
        .unwrap_or_else(|_| list_string(&list, None, "deployment_target", &list_path));
    check_rust_cpu_target();
    // The object's name carries both targets, so that a change of either
    // compiles it anew rather than finding an object newer than its source.
    let object = out_dir.join(format!("metal_host-macos{deployment_target}-{CPU_TARGET}.o"));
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

    link_mlxc(&workspace.join(list_string(&list, Some("mlx-c"), "build_dir", &list_path)));
    link_llamacpp(&workspace.join(list_string(&list, Some("llama.cpp"), "build_dir", &list_path)));

    build_identity(&workspace, &deployment_target);
}

/// The string value of `key` in the list's text: the first occurrence, or
/// with `project` the first after that project's `"name"` entry. The list is
/// the build configuration this script and the audit share; a value that is
/// not there fails the build naming the file.
fn list_string(text: &str, project: Option<&str>, key: &str, path: &Path) -> String {
    let start = project.map_or(Some(0), |name| text.find(&format!("\"name\": \"{name}\"")));
    let value = start.and_then(|start| {
        let rest = &text[start..];
        let after_key = &rest[rest.find(&format!("\"{key}\""))? + key.len() + 2..];
        let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
        Some(after_colon[..after_colon.find('"')?].to_string())
    });
    value.unwrap_or_else(|| {
        panic!(
            "{} names no string \"{key}\"{}",
            path.display(),
            project.map(|name| format!(" for {name}")).unwrap_or_default()
        )
    })
}

/// Refuses a build whose Rust objects are compiled for another CPU than
/// [`CPU_TARGET`]: cargo hands the script the flags it passes rustc, and
/// `.cargo/config.toml` names the target there (module header, `# The
/// targets`). A `RUSTFLAGS` in the environment replaces that setting, and
/// the build then stops here rather than compile the Rust code for another
/// target than the Objective-C object.
fn check_rust_cpu_target() {
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let targets: Vec<&str> = flags
        .split('\u{1f}')
        .filter_map(|flag| flag.strip_prefix("-C").unwrap_or(flag).strip_prefix("target-cpu="))
        .collect();
    assert!(
        targets == [CPU_TARGET],
        "the Rust objects are compiled for the CPU target(s) {targets:?}, not {CPU_TARGET}, which build.rs passes to clang; .cargo/config.toml sets `-C target-cpu={CPU_TARGET}` in rustflags, and a RUSTFLAGS in the environment replaces it"
    );
}

/// Emits the link line of the mlx-c archives in `directory` and what their
/// undefined symbols need beyond the frameworks linked already (the module
/// header says how the list was read). Fails the build when an archive is
/// missing, naming it and the target that builds it, rather than leaving the
/// linker to report an unknown library.
fn link_mlxc(directory: &Path) {
    for name in MLXC_ARCHIVES {
        let archive = directory.join(format!("lib{name}.a"));
        println!("cargo:rerun-if-changed={}", archive.display());
        assert!(
            archive.is_file(),
            "{} is missing; the MLX path links the mlx-c archives from the build directory {FOREIGN_LIST} names (run `make mlxc`)",
            archive.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", directory.display());
    for name in MLXC_ARCHIVES {
        println!("cargo:rustc-link-lib=static:-bundle={name}");
    }
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=dylib=c++");
}

/// Emits the link line of the llama.cpp archives in `directory` (module
/// header, `# The llama.cpp archives`); fails the build when one is missing.
fn link_llamacpp(directory: &Path) {
    for name in LLAMACPP_ARCHIVES {
        let archive = directory.join(format!("lib{name}.a"));
        println!("cargo:rerun-if-changed={}", archive.display());
        assert!(
            archive.is_file(),
            "{} is missing; the llama.cpp path links the library build's archives from the build directory {FOREIGN_LIST} names (run `make llamacpp`)",
            archive.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", directory.display());
    for name in LLAMACPP_ARCHIVES {
        println!("cargo:rustc-link-lib=static:-bundle={name}");
    }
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
        .arg(format!("-mcpu={CPU_TARGET}"))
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
    let description = format!(
        "commit {commit_text}; {tree}; profile {profile}; deployment target macOS {deployment_target}; CPU target {CPU_TARGET}"
    );
    println!("cargo:rustc-env=ASIRL_BUILD_COMMIT={commit_text}");
    println!("cargo:rustc-env=ASIRL_BUILD_ID={build_id}");
    println!("cargo:rustc-env=ASIRL_BUILD_DESCRIPTION={description}");
}
