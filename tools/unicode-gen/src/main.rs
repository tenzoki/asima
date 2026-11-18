//! `unicode-gen`: emits the runtime's Unicode lookup tables as Rust sources
//! from the Unicode Character Database files under `data/ucd/<version>/`.
//! Standard library only, never linked into the runtime: its output is
//! source text the runtime compiles (plan step 28).
//!
//! ```text
//! unicode-gen <kind> --ucd data/ucd/<version> --out runtime/src/unicode/tables_<kind>.rs
//! ```
//!
//! The kinds are `category` (the general category, from `UnicodeData.txt`),
//! `white-space` (the `White_Space` property, from `PropList.txt`),
//! `decomposition` (the full canonical decomposition and the canonical
//! combining class, from `UnicodeData.txt`) and `grapheme` (the
//! `Grapheme_Cluster_Break`, `Extended_Pictographic` and
//! `Indic_Conjunct_Break` properties, from `GraphemeBreakProperty.txt`,
//! `emoji-data.txt` and `DerivedCoreProperties.txt`) and `composition`
//! (the primary composites and the `NFC_Quick_Check` property, from
//! `UnicodeData.txt` and `CompositionExclusions.txt`). The directory's
//! name is the Unicode version, and the generated module's header records it
//! with the inputs' SHA-256 and the invocation, so that a regeneration is
//! reproducible and `git diff --exit-code` after `make unicode-tables`
//! proves the committed tables match their inputs.
//!
//! A kind is one module with a `generate` function that reads its files
//! through [`ucd`] and returns an [`emit::Table`]; [`emit::render`] writes
//! the module. A new kind is one more such module and a line in [`run`]'s
//! match, with the table encodings of [`emit`] reused where the data is a
//! map from every code point to a small value.
//!
//! Exit 0 when the file was written, 1 on a failure, 2 on a usage error.

mod category;
mod composition;
mod decomposition;
mod emit;
mod grapheme;
// The runtime's SHA-256, included as source: the tool generates sources the
// runtime compiles, so it cannot depend on the runtime's crate. It uses
// `hex` alone.
#[path = "../../../runtime/src/sha256.rs"]
#[allow(dead_code, reason = "the tool uses `hex` alone of the runtime's module")]
mod sha256;
mod ucd;
mod white_space;

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// A failure the tool reports and exits 1 on.
#[derive(Debug)]
pub struct Failure(String);

impl Failure {
    fn new(message: String) -> Self {
        Self(message)
    }

    fn at(path: &Path, line: usize, reason: &str) -> Self {
        Self(format!("{}:{line}: {reason}", path.display()))
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The input files a kind reads, recorded with their hashes for the header.
#[derive(Default)]
pub struct Inputs(Vec<emit::Input>);

impl Inputs {
    /// Hashes the file at `path` and records it; returns the path for reading.
    fn record(&mut self, path: PathBuf) -> Result<PathBuf, Failure> {
        let bytes = fs::read(&path).map_err(|error| Failure::new(format!("{}: {error}", path.display())))?;
        self.0.push(emit::Input { path: path.display().to_string(), sha256: sha256::hex(&bytes) });
        Ok(path)
    }

    fn take(&mut self) -> Vec<emit::Input> {
        std::mem::take(&mut self.0)
    }
}

struct Arguments {
    kind: String,
    ucd: PathBuf,
    out: PathBuf,
}

const USAGE: &str = "usage: unicode-gen <category|white-space|decomposition|grapheme|composition> --ucd <data/ucd/version> --out <file>";

fn parse_arguments(args: &[String]) -> Result<Arguments, String> {
    let mut kind = None;
    let mut ucd = None;
    let mut out = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--ucd" => ucd = Some(PathBuf::from(iter.next().ok_or("--ucd takes a directory")?)),
            "--out" => out = Some(PathBuf::from(iter.next().ok_or("--out takes a file")?)),
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other if kind.is_none() => kind = Some(other.to_string()),
            other => return Err(format!("unexpected argument {other}")),
        }
    }
    Ok(Arguments {
        kind: kind.ok_or("the kind is missing")?,
        ucd: ucd.ok_or("--ucd is missing")?,
        out: out.ok_or("--out is missing")?,
    })
}

/// The Unicode version a UCD directory holds: its name, digits and dots.
fn version_of(ucd: &Path) -> Result<String, Failure> {
    let name = ucd.file_name().and_then(|name| name.to_str()).unwrap_or("");
    let well_formed = !name.is_empty()
        && name.split('.').all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()));
    if well_formed {
        Ok(name.to_string())
    } else {
        Err(Failure::new(format!("{}: the directory's name is not a Unicode version", ucd.display())))
    }
}

fn run(arguments: &Arguments, invocation: &str) -> Result<(), Failure> {
    let version = version_of(&arguments.ucd)?;
    let mut inputs = Inputs::default();
    let table = match arguments.kind.as_str() {
        "category" => category::generate(&arguments.ucd, &version, &mut inputs)?,
        "white-space" => white_space::generate(&arguments.ucd, &version, &mut inputs)?,
        "decomposition" => decomposition::generate(&arguments.ucd, &version, &mut inputs)?,
        "grapheme" => grapheme::generate(&arguments.ucd, &version, &mut inputs)?,
        "composition" => composition::generate(&arguments.ucd, &version, &mut inputs)?,
        other => return Err(Failure::new(format!("unknown table kind {other}; {USAGE}"))),
    };
    let text = emit::render(&table, invocation);
    fs::write(&arguments.out, text).map_err(|error| Failure::new(format!("{}: {error}", arguments.out.display())))?;
    println!("unicode-gen: wrote {} (Unicode {}, {} items)", arguments.out.display(), table.version, table.items.len());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arguments = match parse_arguments(&args) {
        Ok(arguments) => arguments,
        Err(reason) => {
            eprintln!("unicode-gen: {reason}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let invocation = format!("unicode-gen {}", args.join(" "));
    match run(&arguments, &invocation) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("unicode-gen: {failure}");
            ExitCode::from(1)
        }
    }
}
