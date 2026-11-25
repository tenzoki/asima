//! The router: which backend a load takes, and with which weights (spec
//! C9; layer plan `261115-1524-…`, step 12).
//!
//! The routing travels inside the library. `bench/harness/routing.py`
//! generates `runtime/routing.json` from the routing entries of the
//! manifest `bench/models.toml` (that module's header holds the file's
//! shape), and this module embeds the file and parses it once with the
//! runtime's own JSON reader ([`embedded`]). The file holds one table per
//! chip class ([`ChipClass`], from `crate::device` and nowhere else):
//!
//! - **members**, the models of the set, keyed by the SHA-256 of their
//!   `config.json` as the manifest records it, each with the class's
//!   backend, weights and, on the M3 class, the Apple9 kernels that ship
//!   for it (decision `261116-2028-how-does-the-runtime-recognise-…`,
//!   option 1);
//! - **families**, per `model_type` of the members, the preference order of
//!   the family rule for a model outside the set: the members' backend
//!   first, then every other backend with model code for the family or an
//!   entry of the pending list admitting it (decision `261115-1524-what-key-does-the-router-read-…`, option 1).
//!
//! # The choice
//!
//! [`Table::choose`] answers for a parsed configuration, the hash of its
//! file ([`config_key`]) and the caller's options, in this order, each case
//! excluding the later ones:
//!
//! | The load | The backend | [`Reason`] |
//! |---|---|---|
//! | names a backend | that one, refused where its predicate refuses | [`Reason::Override`] |
//! | is a member of the device's class | the member's entry | [`Reason::Member`] |
//! | is of a family of the class's table | the first in the family's order whose predicate admits it | [`Reason::Family`] |
//! | is of no family of the table | refused, naming the architecture and the backends asirl has for it | — |
//!
//! The predicates are [`Backend::serves`]. A model whose `config.json`
//! differs from a member's by a single byte is no member: it takes the
//! family rule and the M2 variants, and nothing about its speed or
//! closeness is claimed (C8, C9). The Apple9 kernels of a member apply
//! where the load runs the member's own backend, whatever the reason. The
//! `weights` option overrides the entry's weights where the backend offers
//! them ([`Backend::weights_for`]). Nothing falls back: a load whose chosen
//! backend then fails reports that backend and the reason (C9, "7:1").
//!
//! The table carries the generator's static capability list too, and the
//! unit test here holds [`Backend::model_types`], [`Backend::kinds`] and
//! [`Backend::weights`] to it, so the predicates and the family orders the
//! generator wrote cannot drift apart.
//!
//! # Admitted ahead of the model code
//!
//! The table's `pending` list ([`Pending`]) names, per backend and family,
//! what the manifest admits although this build has no model code for it,
//! with the plan step that brings the code up (`bench/harness/manifest.py`,
//! `BACKEND_PENDING`; companion plan `261124-2006-…`, step 39). The unit
//! test holds it disjoint from the predicates, so a backend and a family
//! fall in exactly one of three cases: the predicate serves it, `pending`
//! names it, or neither. Where the backend an override, a member or the
//! family rule names fails [`Backend::serves`] and `pending` names the
//! configuration's family for it, the load is refused with
//! [`Code::Unsupported`](crate::error::Code::Unsupported) as not yet
//! supported, naming the step ([`Table::not_yet_supported`]); otherwise the
//! predicate's refusal stands. Layer step 22 lifted the list's last entry
//! (Ministral on llama.cpp), so the committed table's list is empty on
//! every backend, which the unit test holds; the mechanism stays for an
//! entry filed later.
//!
//! # A GGUF file a caller brings
//!
//! A load whose path ends in `.gguf` ([`is_caller_gguf`]) names a GGUF file
//! a caller brings for a model outside the set (spec C5, C9; companion plan
//! `261116-1028-…`, step 27). It has no `config.json`, so the table does not
//! route it: it goes to llama.cpp, the one backend that reads the form
//! ([`caller_gguf`]), reported as [`Reason::File`], or as
//! [`Reason::Override`] where the caller named llama.cpp. An override naming
//! another backend is refused, naming it, and the file's weights are the
//! ones it holds ([`GGUF_WEIGHTS`]).
//!
//! `runtime/routing.json` is the table of the routing entries of
//! `bench/models.toml`, which carry the nine encoders (layer plan step 13).
//! `crate::model::Model::load` asks the router on every load, with the
//! device's chip class, and loads the backend it answers (layer plan step
//! 14; `crate::model::route_load`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use crate::config::{FILE_NAME, ModelConfig};
use crate::device::ChipClass;
use crate::error::Error;
use crate::json::Value;
use crate::model::{Backend, LoadOptions};

/// The generated table, embedded at build time.
pub const ROUTING_JSON: &str = include_str!("../routing.json");

/// The schema number of the generated file (`bench/harness/routing.py`).
pub const SCHEMA: u64 = 1;

/// Why a load took its backend (module header, `# The choice`). The numbers
/// are the C interface's `ASIRL_ROUTE_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Reason {
    /// The load is a member of the device's chip class: its entry routed it.
    Member = 1,
    /// The load is outside the set: the family rule chose.
    Family = 2,
    /// The caller named the backend.
    Override = 3,
    /// The input is a GGUF file a caller brings, which llama.cpp alone
    /// reads (module header, `# A GGUF file a caller brings`).
    File = 4,
}

impl Reason {
    /// The integer the C interface returns for this reason.
    #[must_use]
    pub fn number(self) -> i32 {
        self as i32
    }

    /// The reason in records: `member`, `family`, `override` or `file`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Reason::Member => "member",
            Reason::Family => "family",
            Reason::Override => "override",
            Reason::File => "file",
        }
    }
}

/// The extension of a GGUF file a caller brings (module header, `# A GGUF
/// file a caller brings`).
pub const GGUF_EXTENSION: &str = "gguf";

/// The weights a load of a GGUF file a caller brings runs: the file's own,
/// as it holds them.
pub const GGUF_WEIGHTS: &str = "gguf";

/// Whether `path` names a GGUF file a caller brings: it ends in `.gguf`, in
/// any case (module header, `# A GGUF file a caller brings`).
#[must_use]
pub fn is_caller_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case(GGUF_EXTENSION))
}

/// The route of a GGUF file a caller brings under `options` (module header,
/// `# A GGUF file a caller brings`): llama.cpp, as [`Reason::File`], or as
/// [`Reason::Override`] where the load option names llama.cpp. An override
/// naming another backend is refused as
/// [`Code::Unsupported`](crate::error::Code::Unsupported) naming it, and a
/// `weights` option as [`Code::Argument`](crate::error::Code::Argument):
/// the file's weights are what it holds.
pub fn caller_gguf(options: &LoadOptions) -> Result<Route, Error> {
    let reason = match options.backend {
        None => Reason::File,
        Some(Backend::LlamaCpp) => Reason::Override,
        Some(other) => {
            return Err(Error::unsupported(format!(
                "the load option backend names {}, and a GGUF file a caller brings loads over llamacpp alone, the one backend that reads the form",
                other.name()
            )));
        }
    };
    if let Some(weights) = &options.weights {
        return Err(Error::argument(format!(
            "the load option weights names \"{weights}\", and a GGUF file a caller brings runs the weights it holds; leave weights unset"
        )));
    }
    Ok(Route { backend: Backend::LlamaCpp, weights: GGUF_WEIGHTS, reason, member: None, apple9_kernels: Vec::new() })
}

/// The router's answer for one load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    /// The backend the load takes.
    pub backend: Backend,
    /// The weights it runs.
    pub weights: &'static str,
    /// Why it takes the backend.
    pub reason: Reason,
    /// The member's name, where the configuration is one.
    pub member: Option<String>,
    /// The Apple9 kernels that ship for the member on the M3 class, where
    /// the load runs the member's backend; empty otherwise.
    pub apple9_kernels: Vec<String>,
}

/// One backend's entry of the capability list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    /// The `model_type`s it has model code for.
    pub model_types: Vec<String>,
    /// The kinds it answers.
    pub kinds: Vec<String>,
    /// The weights it offers.
    pub weights: Vec<String>,
}

/// One entry of the pending list: what the manifest admits for a family on
/// a backend ahead of its model code (module header, `# Admitted ahead of
/// the model code`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pending {
    /// The kind the entry admits.
    pub kind: String,
    /// The weights it admits.
    pub weights: Vec<String>,
    /// The plan step that brings the model code up.
    pub lifted_by: String,
}

/// A model of the set, as the table of one chip class holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Member {
    /// The model's name in the manifest.
    pub name: String,
    /// Its family.
    pub model_type: String,
    /// The backend the class's entry names.
    pub backend: Backend,
    /// The weights it names.
    pub weights: String,
    /// The Apple9 kernels that ship for it; always empty on the M2 class.
    pub apple9_kernels: Vec<String>,
}

/// The table of one chip class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassTable {
    /// The machine that measured the class's entries.
    pub machine: String,
    /// The members by the SHA-256 of their `config.json`.
    pub members: HashMap<String, Member>,
    /// The preference order of each family.
    pub families: HashMap<String, Vec<Backend>>,
}

/// The parsed routing table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    /// The capability list, one entry per backend of the file.
    pub capabilities: HashMap<String, Capability>,
    /// The pending list: backend, then family.
    pub pending: HashMap<String, HashMap<String, Pending>>,
    m2: ClassTable,
    m3: ClassTable,
}

/// The embedded table, parsed at the first call; a table that does not
/// parse is the same error at every call.
pub fn embedded() -> Result<&'static Table, Error> {
    static TABLE: OnceLock<Result<Table, Error>> = OnceLock::new();
    TABLE.get_or_init(|| Table::parse(ROUTING_JSON)).as_ref().map_err(Clone::clone)
}

/// The key a model directory is recognised by: the SHA-256 of its
/// `config.json`, in 64 lowercase hex digits.
pub fn config_key(dir: &Path) -> Result<String, Error> {
    let path = dir.join(FILE_NAME);
    let bytes = std::fs::read(&path).map_err(|error| Error::io(error.to_string()).in_file(&path))?;
    Ok(crate::sha256::hex(&bytes))
}

impl Table {
    /// Parses the text of a routing table (`bench/harness/routing.py`,
    /// module header). Anything the generator would not write is a format
    /// error naming the place.
    pub fn parse(text: &str) -> Result<Table, Error> {
        let root = Value::parse(text.as_bytes()).map_err(|error| fault(&error.to_string()))?;
        if root.get("schema").and_then(Value::as_u64) != Some(SCHEMA) {
            return Err(fault(&format!("schema is not {SCHEMA}")));
        }
        let mut capabilities = HashMap::new();
        for (name, entry) in object(&root, "capabilities")? {
            Backend::parse(name).map_err(|_| fault(&format!("capabilities names the unknown backend {name}")))?;
            let list = |key: &str| strings(entry.get(key), &format!("capabilities.{name}.{key}"));
            let capability =
                Capability { model_types: list("model_types")?, kinds: list("kinds")?, weights: list("weights")? };
            capabilities.insert(name.clone(), capability);
        }
        let pending = pending_list(&root)?;
        let classes = root.get("classes").ok_or_else(|| fault("classes is missing"))?;
        let class = |name: &str| {
            classes
                .get(name)
                .ok_or_else(|| fault(&format!("classes.{name} is missing")))
                .and_then(|value| class_table(value, name))
        };
        Ok(Table { capabilities, pending, m2: class(ChipClass::M2.name())?, m3: class(ChipClass::M3.name())? })
    }

    /// The table of chip class `class`.
    #[must_use]
    pub fn class(&self, class: ChipClass) -> &ClassTable {
        match class {
            ChipClass::M2 => &self.m2,
            ChipClass::M3 => &self.m3,
        }
    }

    /// The pending entry of `family` on `backend`, where the list names one.
    #[must_use]
    pub fn pending_of(&self, backend: Backend, family: &str) -> Option<&Pending> {
        self.pending.get(backend.name()).and_then(|families| families.get(family))
    }

    /// Whether `backend` serves `config` ([`Backend::serves`]); where it
    /// does not and the pending list names the family for it, the refusal
    /// is the one of the module header, `# Admitted ahead of the model
    /// code` ([`Table::not_yet_supported`]), else the predicate's own.
    pub fn serves(&self, backend: Backend, config: &ModelConfig) -> Result<(), Error> {
        backend.serves(config).map_err(|error| self.not_yet_supported(backend, config).unwrap_or(error))
    }

    /// The refusal of a load the pending list names for `backend` and the
    /// family of `config`: [`Code::Unsupported`](crate::error::Code::Unsupported)
    /// naming the plan step that brings the model code up; `None` where the
    /// list names none.
    #[must_use]
    pub fn not_yet_supported(&self, backend: Backend, config: &ModelConfig) -> Option<Error> {
        self.pending_of(backend, &config.model_type).map(|pending| {
            Error::unsupported(format!(
                "the model path for {} over {} is not yet supported by this build; the routing entry admits it, and plan step {} brings it up",
                config.model_type,
                backend.name(),
                pending.lifted_by
            ))
        })
    }

    /// The route of a load (module header, `# The choice`): `config` is the
    /// parsed `config.json`, `key` its hash ([`config_key`]), `options` the
    /// caller's, of which `backend` and `weights` are read.
    pub fn choose(
        &self,
        class: ChipClass,
        config: &ModelConfig,
        key: &str,
        options: &LoadOptions,
    ) -> Result<Route, Error> {
        let table = self.class(class);
        let member = table.members.get(key);
        let requested = options.weights.as_deref();
        let route = |backend: Backend, reason: Reason, routed: Option<&Member>| -> Result<Route, Error> {
            Ok(Route {
                backend,
                weights: backend.weights_for(
                    &config.model_type,
                    requested,
                    routed.map(|member| member.weights.as_str()),
                )?,
                reason,
                member: member.map(|member| member.name.clone()),
                apple9_kernels: routed.map(|member| member.apple9_kernels.clone()).unwrap_or_default(),
            })
        };

        if let Some(backend) = options.backend {
            self.serves(backend, config)?;
            return route(backend, Reason::Override, member.filter(|member| member.backend == backend));
        }
        if let Some(member) = member {
            self.serves(member.backend, config).map_err(|error| {
                Error::new(
                    error.code(),
                    format!(
                        "the routing entry of {} on chip class {} names {}: {}",
                        member.name,
                        class.name(),
                        member.backend.name(),
                        error.reason()
                    ),
                )
            })?;
            return route(member.backend, Reason::Member, Some(member));
        }
        let Some(order) = table.families.get(&config.model_type) else {
            let capable: Vec<&str> =
                Backend::ALL.into_iter().filter(|backend| backend.serves(config).is_ok()).map(Backend::name).collect();
            let has = if capable.is_empty() {
                "asirl has no backend for it".to_string()
            } else {
                format!("asirl has the backend {} for it; name one in the load option backend", capable.join(", "))
            };
            return Err(Error::unsupported(format!(
                "model_type {} (class {}) is no model of the set and no family of the routing table of chip class {}; {has}",
                config.model_type,
                config.class,
                class.name()
            )));
        };
        let mut refusals = Vec::new();
        for &backend in order {
            match backend.serves(config) {
                Ok(()) => return route(backend, Reason::Family, None),
                Err(error) => refusals.push(error.reason().to_string()),
            }
        }
        // No backend of the order serves the model: the first the pending
        // list names for its family says when one will.
        if let Some(error) = order.iter().find_map(|&backend| self.not_yet_supported(backend, config)) {
            return Err(error);
        }
        Err(Error::unsupported(format!(
            "no backend of the family order of model_type {} on chip class {} admits the model: {}",
            config.model_type,
            class.name(),
            refusals.join("; ")
        )))
    }
}

/// A format error of the routing table.
fn fault(reason: &str) -> Error {
    Error::format(format!("the routing table runtime/routing.json: {reason}"))
}

/// The members of the object `key` of `value`.
fn object<'a>(value: &'a Value, key: &str) -> Result<&'a [(String, Value)], Error> {
    value.get(key).and_then(Value::as_object).ok_or_else(|| fault(&format!("{key} is not an object")))
}

/// A list of strings, `what` naming it in the error.
fn strings(value: Option<&Value>, what: &str) -> Result<Vec<String>, Error> {
    let array = value.and_then(Value::as_array).ok_or_else(|| fault(&format!("{what} is not an array")))?;
    array
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_string)
                .ok_or_else(|| fault(&format!("{what} holds a value that is not a string")))
        })
        .collect()
}

/// A text field of an object, `what` naming it in the error.
fn text(value: &Value, key: &str, what: &str) -> Result<String, Error> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| fault(&format!("{what}.{key} is not a string")))
}

/// A backend named by the field `key`, `what` naming it in the error.
fn backend(name: &str, what: &str) -> Result<Backend, Error> {
    Backend::parse(name).map_err(|_| fault(&format!("{what} names the unknown backend {name}")))
}

/// The pending list of the table `root`: backend, then family (module
/// header, `# Admitted ahead of the model code`).
fn pending_list(root: &Value) -> Result<HashMap<String, HashMap<String, Pending>>, Error> {
    let mut pending = HashMap::new();
    for (name, families) in object(root, "pending")? {
        Backend::parse(name).map_err(|_| fault(&format!("pending names the unknown backend {name}")))?;
        let entries = families.as_object().ok_or_else(|| fault(&format!("pending.{name} is not an object")))?;
        let mut admitted = HashMap::new();
        for (family, entry) in entries {
            let what = format!("pending.{name}.{family}");
            let lifted_by = text(entry, "lifted_by", &what)?;
            if lifted_by.is_empty() {
                return Err(fault(&format!("{what}.lifted_by is empty")));
            }
            let weights = strings(entry.get("weights"), &format!("{what}.weights"))?;
            admitted.insert(family.clone(), Pending { kind: text(entry, "kind", &what)?, weights, lifted_by });
        }
        pending.insert(name.clone(), admitted);
    }
    Ok(pending)
}

/// The table of one class, `name` its key.
fn class_table(value: &Value, name: &str) -> Result<ClassTable, Error> {
    let here = format!("classes.{name}");
    let mut members = HashMap::new();
    for (key, entry) in object(value, "members").map_err(|_| fault(&format!("{here}.members is not an object")))? {
        let what = format!("{here}.members.{key}");
        if key.len() != 64 || !key.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(fault(&format!("{what}: the key is not a SHA-256 in lowercase hex")));
        }
        let member = Member {
            name: text(entry, "name", &what)?,
            model_type: text(entry, "model_type", &what)?,
            backend: backend(&text(entry, "backend", &what)?, &what)?,
            weights: text(entry, "weights", &what)?,
            apple9_kernels: strings(entry.get("apple9_kernels"), &format!("{what}.apple9_kernels"))?,
        };
        if name == ChipClass::M2.name() && !member.apple9_kernels.is_empty() {
            return Err(fault(&format!("{what} names Apple9 kernels on the M2 class")));
        }
        members.insert(key.clone(), member);
    }
    let mut families = HashMap::new();
    for (family, order) in object(value, "families").map_err(|_| fault(&format!("{here}.families is not an object")))? {
        let what = format!("{here}.families.{family}");
        let order =
            strings(Some(order), &what)?.iter().map(|word| backend(word, &what)).collect::<Result<Vec<_>, _>>()?;
        if order.is_empty() {
            return Err(fault(&format!("{what} is empty")));
        }
        families.insert(family.clone(), order);
    }
    Ok(ClassTable { machine: text(value, "machine", &here)?, members, families })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    #[test]
    fn a_gguf_path_routes_to_llamacpp_alone() {
        assert!(is_caller_gguf(Path::new("/m/model.gguf")));
        assert!(is_caller_gguf(Path::new("model.GGUF")));
        assert!(!is_caller_gguf(Path::new("/m/model")));
        assert!(!is_caller_gguf(Path::new("/m/model.gguf.partial")));
        let routed = caller_gguf(&LoadOptions::default()).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!((routed.backend, routed.reason, routed.weights), (Backend::LlamaCpp, Reason::File, GGUF_WEIGHTS));
        assert_eq!((routed.member, routed.apple9_kernels.len()), (None, 0));
        let named = LoadOptions { backend: Some(Backend::LlamaCpp), ..LoadOptions::default() };
        assert_eq!(caller_gguf(&named).unwrap_or_else(|error| panic!("{error}")).reason, Reason::Override);
        for other in [Backend::Mlx, Backend::Own] {
            let error = caller_gguf(&LoadOptions { backend: Some(other), ..LoadOptions::default() }).unwrap_err();
            assert_eq!(error.code(), Code::Unsupported);
            assert!(error.reason().contains(other.name()) && error.reason().contains("llamacpp alone"), "{error}");
        }
        let weights = LoadOptions { weights: Some("q8_0".to_string()), ..LoadOptions::default() };
        assert_eq!(caller_gguf(&weights).unwrap_err().code(), Code::Argument);
        assert_eq!((Reason::File.number(), Reason::File.name()), (4, "file"));
    }

    const BERT: &str = r#"{"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384,
        "num_hidden_layers": 6, "num_attention_heads": 12, "intermediate_size": 1536, "vocab_size": 30522,
        "max_position_embeddings": 512, "type_vocab_size": 2, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
        "pad_token_id": 0, "position_embedding_type": "absolute"}"#;

    const XLMR_TOKENS: &str = r#"{"architectures": ["XLMRobertaForTokenClassification"], "model_type": "xlm-roberta",
        "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
        "vocab_size": 250002, "max_position_embeddings": 514, "type_vocab_size": 1, "layer_norm_eps": 1e-05,
        "hidden_act": "gelu", "pad_token_id": 1, "id2label": {"0": "O", "1": "B-X"}}"#;

    fn config(text: &str) -> ModelConfig {
        ModelConfig::from_value(&Value::parse(text.as_bytes()).expect("JSON")).expect("a configuration")
    }

    /// A table in the generator's shape over two members keyed by the hash
    /// of the texts above: on the M2 class the BERT embedder on the own path
    /// and the XLM-RoBERTa token classifier on MLX, on the M3 class both on
    /// the own path, the embedder with one Apple9 kernel.
    fn fixture() -> Table {
        let bert = crate::sha256::hex(BERT.as_bytes());
        let xlmr = crate::sha256::hex(XLMR_TOKENS.as_bytes());
        let member = |name: &str, model_type: &str, backend: &str, kernels: &str| {
            format!(
                r#"{{"name": "{name}", "model_type": "{model_type}", "backend": "{backend}", "weights": "f16", "apple9_kernels": [{kernels}]}}"#
            )
        };
        let text = format!(
            r#"{{"schema": 1, "source": "a fixture", "capabilities": {{}}, "pending": {{}},
              "classes": {{
                "m2": {{"machine": "apple-m2-max-64gb",
                        "members": {{"{bert}": {}, "{xlmr}": {}}},
                        "families": {{"bert": ["own", "mlx"], "xlm-roberta": ["mlx", "own"]}}}},
                "m3": {{"machine": "apple-m3-max-128gb",
                        "members": {{"{bert}": {}, "{xlmr}": {}}},
                        "families": {{"bert": ["llamacpp", "own"], "xlm-roberta": ["own", "mlx"]}}}}}}}}"#,
            member("tiny-bert", "bert", "own", ""),
            member("tiny-xlmr", "xlm-roberta", "mlx", ""),
            member("tiny-bert", "bert", "own", r#""linear""#),
            member("tiny-xlmr", "xlm-roberta", "own", ""),
        );
        Table::parse(&text).unwrap_or_else(|error| panic!("{error}"))
    }

    fn choose(class: ChipClass, text: &str, options: &LoadOptions) -> Result<Route, Error> {
        fixture().choose(class, &config(text), &crate::sha256::hex(text.as_bytes()), options)
    }

    #[test]
    fn the_embedded_table_parses_and_its_capability_list_is_the_predicates() {
        let table = embedded().unwrap_or_else(|error| panic!("{error}"));
        let mut named: Vec<&str> = table.capabilities.keys().map(String::as_str).collect();
        named.sort_unstable();
        let mut all: Vec<&str> = Backend::ALL.iter().map(|backend| backend.name()).collect();
        all.sort_unstable();
        assert_eq!(named, all, "the capability list names every backend and no other");
        for backend in Backend::ALL {
            let capability = &table.capabilities[backend.name()];
            assert_eq!(capability.model_types, backend.model_types(), "{}: model_types", backend.name());
            assert_eq!(capability.kinds, backend.kinds(), "{}: kinds", backend.name());
            assert_eq!(capability.weights, backend.weights(), "{}: weights", backend.name());
        }
        assert_eq!(table.class(ChipClass::M2).machine, "apple-m2-max-64gb");
        assert_eq!(table.class(ChipClass::M3).machine, "apple-m3-max-128gb");
        // The pending list names every backend, no (backend, family) the
        // predicates serve, and the step that lifts each entry, so a
        // backend and a family fall in exactly one of three cases.
        let mut pending: Vec<&str> = table.pending.keys().map(String::as_str).collect();
        pending.sort_unstable();
        assert_eq!(pending, all, "the pending list names every backend and no other");
        for backend in Backend::ALL {
            for (family, entry) in &table.pending[backend.name()] {
                assert!(
                    !backend.model_types().contains(&family.as_str()),
                    "{}: {family} is pending and served",
                    backend.name()
                );
                assert!(!entry.lifted_by.is_empty(), "{}: {family} names no step", backend.name());
            }
        }
        // Layer step 22 lifted the last entry step 39 filed: the committed
        // list is empty on every backend.
        assert!(table.pending.values().all(HashMap::is_empty), "the pending list holds {:?}", table.pending);
        // Every family order the generator wrote is admitted by the capability
        // list or the pending list, so no order names a backend that has
        // neither model code for the family nor an entry admitting it.
        for class in [ChipClass::M2, ChipClass::M3] {
            for (family, order) in &table.class(class).families {
                for &backend in order {
                    assert!(
                        backend.model_types().contains(&family.as_str()) || table.pending_of(backend, family).is_some(),
                        "{}: {family} names {}",
                        class.name(),
                        backend.name()
                    );
                }
            }
        }
    }

    const QWEN3_5: &str = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
        "tie_word_embeddings": false, "text_config": {"hidden_size": 4096, "num_hidden_layers": 4,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 12288,
        "vocab_size": 248320, "max_position_embeddings": 262144, "rms_norm_eps": 1e-06, "hidden_act": "silu",
        "attn_output_gate": true, "layer_types": ["linear_attention", "linear_attention", "linear_attention",
        "full_attention"], "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128, "mlp_only_layers": [],
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "default",
        "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#;

    const MISTRAL3: &str = r#"{"architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3",
        "text_config": {"hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 16384, "vocab_size": 131072,
        "max_position_embeddings": 262144, "rms_norm_eps": 1e-05, "hidden_act": "silu", "sliding_window": null,
        "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000000.0, "factor": 16.0, "beta_fast": 32.0,
        "beta_slow": 1.0, "original_max_position_embeddings": 16384, "mscale": 1.0, "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1}}, "vision_config": {"hidden_size": 1024}}"#;

    /// A table in the generator's shape with the four approved generative
    /// entries of layer step 20 (the Qwen3.5 model on MLX on both classes,
    /// the Ministral model on llama.cpp on the M2 class and on MLX on the M3
    /// class) and a pending list of one hypothetical entry, Qwen3.5 on
    /// llama.cpp lifted by a step `L99`: the committed list is empty since
    /// layer step 22, and the refusal it drives is held here.
    fn pending_fixture() -> Table {
        let qwen = crate::sha256::hex(QWEN3_5.as_bytes());
        let mistral = crate::sha256::hex(MISTRAL3.as_bytes());
        let member = |name: &str, model_type: &str, backend: &str, weights: &str| {
            format!(
                r#"{{"name": "{name}", "model_type": "{model_type}", "backend": "{backend}", "weights": "{weights}", "apple9_kernels": []}}"#
            )
        };
        let text = format!(
            r#"{{"schema": 1, "source": "a fixture", "capabilities": {{}},
              "pending": {{"own": {{}}, "mlx": {{}},
                "llamacpp": {{"qwen3_5": {{"kind": "generate", "weights": ["q4_k_m"], "lifted_by": "L99"}}}}}},
              "classes": {{
                "m2": {{"machine": "apple-m2-max-64gb",
                        "members": {{"{qwen}": {}, "{mistral}": {}}},
                        "families": {{"qwen3_5": ["mlx", "llamacpp"], "mistral3": ["llamacpp", "mlx"]}}}},
                "m3": {{"machine": "apple-m3-max-128gb",
                        "members": {{"{qwen}": {}, "{mistral}": {}}},
                        "families": {{"qwen3_5": ["mlx", "llamacpp"], "mistral3": ["mlx", "llamacpp"]}}}}}}}}"#,
            member("qwen3.5:9b", "qwen3_5", "mlx", "nvfp4mo_mxfp8"),
            member("ministral-3:14b", "mistral3", "llamacpp", "q8_0"),
            member("qwen3.5:9b", "qwen3_5", "mlx", "nvfp4mo_mxfp8"),
            member("ministral-3:14b", "mistral3", "mlx", "q8_g64"),
        );
        Table::parse(&text).unwrap_or_else(|error| panic!("{error}"))
    }

    fn not_yet(text: &str, class: ChipClass, options: &LoadOptions) -> String {
        let error = pending_fixture()
            .choose(class, &config(text), &crate::sha256::hex(text.as_bytes()), options)
            .expect_err("pending");
        assert_eq!(error.code(), Code::Unsupported, "{error}");
        error.reason().to_string()
    }

    fn routed(text: &str, class: ChipClass, options: &LoadOptions) -> Route {
        pending_fixture()
            .choose(class, &config(text), &crate::sha256::hex(text.as_bytes()), options)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    #[test]
    fn a_generative_member_routes_by_its_entry_on_either_backend_and_one_the_pending_list_names_is_refused_as_not_yet_supported()
     {
        let options = LoadOptions::default();
        let text = |family: &str, backend: &str, step: &str| {
            format!(
                "the model path for {family} over {backend} is not yet supported by this build; the routing entry admits it, and plan step {step} brings it up"
            )
        };
        // Layer step 21 lifted the two MLX entries: each member's own
        // entry routes, in its family's configuration.
        for class in [ChipClass::M2, ChipClass::M3] {
            let route = routed(QWEN3_5, class, &options);
            assert_eq!((route.backend, route.reason, route.weights), (Backend::Mlx, Reason::Member, "nvfp4mo_mxfp8"));
        }
        let route = routed(MISTRAL3, ChipClass::M3, &options);
        assert_eq!((route.backend, route.reason, route.weights), (Backend::Mlx, Reason::Member, "q8_g64"));
        // Layer step 22 lifted the last: Ministral's M2-class entry routes
        // to llama.cpp in q8_0.
        let route = routed(MISTRAL3, ChipClass::M2, &options);
        assert_eq!((route.backend, route.reason, route.weights), (Backend::LlamaCpp, Reason::Member, "q8_0"));
        // By override, the M2 class runs the M3 class's MLX route in the
        // family's own weights, the member's entry naming another backend.
        let mlx = LoadOptions { backend: Some(Backend::Mlx), ..LoadOptions::default() };
        let route = routed(MISTRAL3, ChipClass::M2, &mlx);
        assert_eq!((route.backend, route.reason, route.weights), (Backend::Mlx, Reason::Override, "q8_g64"));
        // A weights name is its family's own.
        let foreign = LoadOptions { weights: Some("nvfp4mo_mxfp8".to_string()), ..mlx.clone() };
        let error = pending_fixture()
            .choose(ChipClass::M2, &config(MISTRAL3), &crate::sha256::hex(MISTRAL3.as_bytes()), &foreign)
            .expect_err("not the family's weights");
        assert_eq!(error.code(), Code::Argument);
        assert!(error.reason().contains("offers q8_g64 for model_type mistral3"), "{error}");
        // By override, the M3 class runs llama.cpp in its first weights, or
        // in the 16 GB evidence's q5_k_m by the load option.
        let llama = LoadOptions { backend: Some(Backend::LlamaCpp), ..LoadOptions::default() };
        let route = routed(MISTRAL3, ChipClass::M3, &llama);
        assert_eq!((route.backend, route.reason, route.weights), (Backend::LlamaCpp, Reason::Override, "q8_0"));
        let q5 = LoadOptions { weights: Some("q5_k_m".to_string()), ..llama.clone() };
        assert_eq!(routed(MISTRAL3, ChipClass::M3, &q5).weights, "q5_k_m");
        // An entry the pending list names is refused as not yet supported,
        // naming its step.
        assert_eq!(not_yet(QWEN3_5, ChipClass::M2, &llama), text("qwen3_5", "llamacpp", "L99"));
        // A backend the pending list names nothing for keeps the predicate's refusal.
        let own = LoadOptions { backend: Some(Backend::Own), ..LoadOptions::default() };
        let reason = not_yet(QWEN3_5, ChipClass::M2, &own);
        assert!(reason.contains("the backend own has no model code for model_type qwen3_5"), "{reason}");
        // Outside the set, the family rule: the first backend of the order
        // with model code, llama.cpp on the M2 class since layer step 22 and
        // MLX on the M3 class, each in its first weights for the family.
        let modified =
            MISTRAL3.replace("\"hidden_act\": \"silu\"", "\"hidden_act\": \"silu\", \"note\": \"fine-tuned\"");
        let route = routed(&modified, ChipClass::M2, &options);
        assert_eq!((route.backend, route.reason, route.weights), (Backend::LlamaCpp, Reason::Family, "q8_0"));
        let route = routed(&modified, ChipClass::M3, &options);
        assert_eq!((route.backend, route.reason, route.weights), (Backend::Mlx, Reason::Family, "q8_g64"));
        // An encoder is no model of the generative families' weights.
        assert_eq!(Backend::Mlx.weights_of("bert"), ["f16"]);
    }

    #[test]
    fn each_backends_lists_are_the_unions_of_its_families() {
        for backend in Backend::ALL {
            let mut kinds: Vec<&str> = Vec::new();
            let mut weights: Vec<&str> = Vec::new();
            for family in backend.model_types() {
                kinds.extend(backend.kinds_of(family).iter().filter(|kind| !kinds.contains(kind)).collect::<Vec<_>>());
                weights.extend(
                    backend.weights_of(family).iter().filter(|name| !weights.contains(name)).collect::<Vec<_>>(),
                );
            }
            assert_eq!(kinds, backend.kinds(), "{}: kinds", backend.name());
            assert_eq!(weights, backend.weights(), "{}: weights", backend.name());
        }
    }

    #[test]
    fn each_class_routes_a_member_by_its_own_entry() {
        let routed = LoadOptions::default();
        let on_m2 = choose(ChipClass::M2, XLMR_TOKENS, &routed).expect("routed");
        let on_m3 = choose(ChipClass::M3, XLMR_TOKENS, &routed).expect("routed");
        assert_eq!((on_m2.backend, on_m2.reason, on_m2.weights), (Backend::Mlx, Reason::Member, "f16"));
        assert_eq!((on_m3.backend, on_m3.reason), (Backend::Own, Reason::Member));
        assert_eq!(on_m2.member.as_deref(), Some("tiny-xlmr"));
    }

    #[test]
    fn a_member_is_recognised_by_its_hash_and_carries_its_apple9_kernels_on_the_m3_class_only() {
        let routed = LoadOptions::default();
        let on_m3 = choose(ChipClass::M3, BERT, &routed).expect("routed");
        assert_eq!(on_m3.member.as_deref(), Some("tiny-bert"));
        assert_eq!((on_m3.backend, on_m3.reason), (Backend::Own, Reason::Member));
        assert_eq!(on_m3.apple9_kernels, ["linear"]);
        let on_m2 = choose(ChipClass::M2, BERT, &routed).expect("routed");
        assert!(on_m2.apple9_kernels.is_empty());
    }

    #[test]
    fn a_modified_config_takes_the_family_rule_and_no_apple9_kernel() {
        // One field more: the same architecture, another file, so no member.
        let modified = BERT.replace("\"hidden_act\": \"gelu\"", "\"hidden_act\": \"gelu\", \"note\": \"fine-tuned\"");
        let routed = LoadOptions::default();
        let on_m2 = choose(ChipClass::M2, &modified, &routed).expect("routed");
        assert_eq!((on_m2.backend, on_m2.reason, on_m2.member.as_deref()), (Backend::Own, Reason::Family, None));
        // On the M3 class the order starts with a backend whose predicate
        // refuses BERT; the router takes the first that admits it.
        let on_m3 = choose(ChipClass::M3, &modified, &routed).expect("routed");
        assert_eq!((on_m3.backend, on_m3.reason), (Backend::Own, Reason::Family));
        assert!(on_m3.apple9_kernels.is_empty(), "a model outside the set runs the M2 variants");
    }

    #[test]
    fn the_callers_backend_wins_and_is_refused_where_its_predicate_refuses() {
        let mlx = LoadOptions { backend: Some(Backend::Mlx), ..LoadOptions::default() };
        let route = choose(ChipClass::M3, BERT, &mlx).expect("MLX has BERT model code");
        assert_eq!(
            (route.backend, route.reason, route.member.as_deref()),
            (Backend::Mlx, Reason::Override, Some("tiny-bert"))
        );
        assert!(route.apple9_kernels.is_empty(), "the member's kernels belong to its own backend");
        let own = LoadOptions { backend: Some(Backend::Own), ..LoadOptions::default() };
        assert_eq!(choose(ChipClass::M3, BERT, &own).expect("own").apple9_kernels, ["linear"]);
        let llama = LoadOptions { backend: Some(Backend::LlamaCpp), ..LoadOptions::default() };
        let error = choose(ChipClass::M2, BERT, &llama).expect_err("llama.cpp has no BERT model code");
        assert_eq!(error.code(), Code::Unsupported);
        assert!(error.reason().contains("llamacpp") && error.reason().contains("bert"), "{error}");
    }

    #[test]
    fn a_family_absent_from_the_table_is_refused_naming_the_architecture_and_the_backends() {
        let table = fixture();
        let mut config = config(XLMR_TOKENS);
        config.model_type = "xlm-token".to_string();
        let error =
            table.choose(ChipClass::M2, &config, &"0".repeat(64), &LoadOptions::default()).expect_err("no family");
        assert_eq!(error.code(), Code::Unsupported);
        let reason = error.reason();
        assert!(reason.contains("model_type xlm-token") && reason.contains("chip class m2"), "{error}");
        assert!(reason.contains("asirl has the backend own, mlx for it"), "{error}");
    }

    #[test]
    fn the_weights_option_overrides_where_the_backend_offers_them() {
        let f16 = LoadOptions { weights: Some("f16".to_string()), ..LoadOptions::default() };
        assert_eq!(choose(ChipClass::M2, BERT, &f16).expect("offered").weights, "f16");
        let other = LoadOptions { weights: Some("q4_0".to_string()), ..LoadOptions::default() };
        let error = choose(ChipClass::M2, BERT, &other).expect_err("not offered");
        assert_eq!(error.code(), Code::Argument);
        assert!(
            error.reason().contains("\"q4_0\"") && error.reason().contains("offers f16 for model_type bert"),
            "{error}"
        );
    }

    #[test]
    fn the_key_is_the_sha256_of_the_file() {
        let dir = std::env::temp_dir().join(format!("asirl-route-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        std::fs::write(dir.join(FILE_NAME), BERT).expect("config.json is written");
        assert_eq!(config_key(&dir).expect("read"), crate::sha256::hex(BERT.as_bytes()));
        std::fs::remove_dir_all(&dir).expect("removed");
        assert_eq!(config_key(&dir).expect_err("gone").code(), Code::Io);
    }

    #[test]
    fn a_table_the_generator_would_not_write_is_refused() {
        for (text, needle) in [
            (r#"{"schema": 2}"#, "schema is not 1"),
            (r#"{"schema": 1, "capabilities": {"onnx": {}}, "classes": {}}"#, "unknown backend onnx"),
            (r#"{"schema": 1, "capabilities": {}, "classes": {}}"#, "pending is not an object"),
            (
                r#"{"schema": 1, "capabilities": {}, "pending": {"onnx": {}}, "classes": {}}"#,
                "pending names the unknown backend onnx",
            ),
            (
                r#"{"schema": 1, "capabilities": {}, "pending": {"mlx": {"qwen3_5": {"kind": "generate", "weights": [], "lifted_by": ""}}}, "classes": {}}"#,
                "pending.mlx.qwen3_5.lifted_by is empty",
            ),
            (r#"{"schema": 1, "capabilities": {}, "pending": {}, "classes": {}}"#, "classes.m2 is missing"),
        ] {
            let error = Table::parse(text).expect_err(text);
            assert_eq!(error.code(), Code::Format);
            assert!(error.reason().contains(needle), "{error}");
        }
        let kernels_on_m2 = format!(
            r#"{{"schema": 1, "capabilities": {{}}, "pending": {{}}, "classes": {{"m2": {{"machine": "x", "families": {{}}, "members": {{"{}": {{"name": "a", "model_type": "bert", "backend": "own", "weights": "f16", "apple9_kernels": ["linear"]}}}}}}}}}}"#,
            "0".repeat(64)
        );
        assert!(
            Table::parse(&kernels_on_m2)
                .expect_err("kernels on m2")
                .reason()
                .contains("Apple9 kernels on the M2 class")
        );
    }
}
