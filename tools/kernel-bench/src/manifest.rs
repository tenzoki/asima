//! The model entries of `bench/models.toml`, read for the keys this tool
//! needs. The format is `bench/harness/manifest.py`'s; this reader takes the
//! subset it relies on: one `[[models]]` header per entry, and below it, up
//! to the next header, lines of `key = "string"`, `key = integer` or
//! `key = bool`. The tables that follow an entry (`[models.tokenizer]`,
//! `[[models.files]]`, ...) are skipped up to the next `[[models]]`, and a
//! `#` outside quotes starts a comment.

/// One `[[models]]` entry, the keys this tool reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    /// `name`.
    pub name: String,
    /// `dir`, the directory under `models/`, `bench/requests/`, `bench/reference/` and `bench/results/baseline/`.
    pub dir: String,
    /// `kind`: `embed`, `label_tokens`, `label_pairs` or `generate`.
    pub kind: String,
    /// `architecture`.
    pub architecture: String,
    /// `precision`: `fp32`, `fp16` or `bf16`.
    pub precision: String,
    /// `pooling`, for an embedder.
    pub pooling: Option<String>,
    /// `dimension`, for an embedder.
    pub dimension: Option<u32>,
    /// `token_limit`.
    pub token_limit: u32,
}

/// Reads every `[[models]]` entry of the manifest text.
pub fn read(text: &str) -> Result<Vec<ModelEntry>, String> {
    let mut entries = Vec::new();
    let mut current: Option<Vec<(String, String)>> = None;
    let mut in_entry = false;
    for (line_number, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            if let Some(keys) = current.take() {
                entries.push(entry(&keys).map_err(|error| format!("entry ending before line {line_number}: {error}"))?);
            }
            if line == "[[models]]" {
                current = Some(Vec::new());
                in_entry = true;
            } else {
                in_entry = false;
            }
            continue;
        }
        if !in_entry {
            continue;
        }
        let (key, value) =
            line.split_once('=').ok_or_else(|| format!("line {}: no `=` in `{line}`", line_number + 1))?;
        let value = value.trim();
        let value = value.strip_prefix('"').and_then(|rest| rest.strip_suffix('"')).unwrap_or(value);
        if let Some(keys) = current.as_mut() {
            keys.push((key.trim().to_string(), value.to_string()));
        }
    }
    if let Some(keys) = current.take() {
        entries.push(entry(&keys).map_err(|error| format!("last entry: {error}"))?);
    }
    Ok(entries)
}

fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (index, character) in line.char_indices() {
        match character {
            '"' => quoted = !quoted,
            '#' if !quoted => return &line[..index],
            _ => {}
        }
    }
    line
}

fn entry(keys: &[(String, String)]) -> Result<ModelEntry, String> {
    let text = |name: &str| {
        keys.iter().find(|(key, _)| key == name).map(|(_, value)| value.clone()).ok_or_else(|| format!("no `{name}`"))
    };
    let optional = |name: &str| keys.iter().find(|(key, _)| key == name).map(|(_, value)| value.clone());
    let number = |value: String, name: &str| value.parse::<u32>().map_err(|_| format!("`{name}` is not an integer"));
    Ok(ModelEntry {
        name: text("name")?,
        dir: text("dir")?,
        kind: text("kind")?,
        architecture: text("architecture")?,
        precision: text("precision")?,
        pooling: optional("pooling"),
        dimension: optional("dimension").map(|value| number(value, "dimension")).transpose()?,
        token_limit: number(text("token_limit")?, "token_limit")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_are_read_and_their_tables_skipped() {
        let text = "schema = 1\n[roots]\nax = \"x\"\n\n[[models]]\nname = \"a\" # note\ndir = \"a\"\nkind = \"embed\"\narchitecture = \"bert\"\nprecision = \"fp32\"\n# max_seq_length\ntoken_limit = 256\npooling = \"mean\"\ndimension = 384\n\n[models.tokenizer]\nfamily = \"wordpiece\"\n\n[[models.files]]\npath = \"m\"\n\n[[models]]\nname = \"b\"\ndir = \"b\"\nkind = \"label_tokens\"\narchitecture = \"xlm-roberta\"\nprecision = \"bf16\"\ntoken_limit = 512\n";
        let entries = read(text).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].pooling.as_deref(), Some("mean"));
        assert_eq!(entries[0].dimension, Some(384));
        assert_eq!(entries[1].name, "b");
        assert_eq!(entries[1].pooling, None);
        assert_eq!(entries[1].token_limit, 512);
        assert!(read("[[models]]\nname = \"a\"\n").is_err(), "a missing key");
    }
}
