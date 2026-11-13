//! The state-dictionary subset of the pickle format: the `data.pkl` entry of
//! a checkpoint archive read as a description of tensors, with
//! nothing executed.
//!
//! A pickle stream is a program for a stack machine, and a general reader
//! runs it, importing and calling what the stream names. This reader does
//! not. It interprets **the fixed set of instructions a state dictionary
//! uses** and refuses every other instruction and every other global with an
//! error that names it and its byte position. The set, read in the two
//! archives of the model set on 2026-11-13 (`BAAI/bge-m3`, protocol 2,
//! 391 tensors; `dmargutierrez/xlm-roberta-base-mapa_coarse-ner`, protocol
//! 2, 200 tensors) and completed from what `torch.save` writes for a state
//! dictionary:
//!
//! | Instruction | What the reader does |
//! |---|---|
//! | `PROTO` | requires protocol 2, the one `torch.save` writes |
//! | `EMPTY_DICT`, `EMPTY_TUPLE`, `MARK`, `TUPLE`, `TUPLE1`–`TUPLE3`, `SETITEM`, `SETITEMS` | build the values of the stack machine |
//! | `BINUNICODE`, `BININT`, `BININT1`, `BININT2`, `LONG1`, `NEWTRUE`, `NEWFALSE`, `NONE` | push a string, an integer, a boolean, `None` |
//! | `BINPUT`, `LONG_BINPUT`, `BINGET`, `LONG_BINGET` | the memo, a table of values by index |
//! | `GLOBAL` | one of exactly `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_parameter` and the storage classes of [`StorageType`]; any other global is refused by name |
//! | `BINPERSID` | the persistent id `('storage', <storage class>, <key>, <location>, <elements>)` becomes a [`Storage`] |
//! | `REDUCE` | on `OrderedDict` with no arguments an empty dictionary; on `_rebuild_tensor_v2` with `(storage, offset, shape, stride, requires_grad, hooks[, metadata])` a tensor description; on `_rebuild_parameter` with `(tensor, requires_grad, hooks)` the tensor itself; anything else is refused |
//! | `BUILD` | on a dictionary with a dictionary as state, the state is dropped: it is the `_metadata` of an `OrderedDict`, module versions and no tensor; anything else is refused |
//! | `STOP` | the one value left on the stack is the dictionary; every value in it is a tensor |
//!
//! The result is [`parse`]'s list of [`TensorDesc`], one per entry of the
//! dictionary in its order: the storage key, the offset in elements, the
//! shape and the stride, and the element type from the storage class. The
//! caller ([`super::torch_zip`]) resolves the storage keys to the archive's
//! entries and decides what to do with a stride that is not the contiguous
//! one.
//!
//! Every refusal is [`Code::Format`](crate::error::Code::Format): the format
//! this module reads is the state-dictionary subset, and a stream outside it
//! is not that format, whatever else it may be.

use std::fmt;

use crate::error::Error;

use super::safetensors::Dtype;

/// The storage classes of `torch`, with the element type each holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageType {
    /// `torch.FloatStorage`, F32.
    Float,
    /// `torch.HalfStorage`, F16.
    Half,
    /// `torch.BFloat16Storage`, BF16.
    BFloat16,
    /// `torch.DoubleStorage`, F64.
    Double,
    /// `torch.LongStorage`, I64.
    Long,
    /// `torch.IntStorage`, I32.
    Int,
    /// `torch.ShortStorage`, I16.
    Short,
    /// `torch.CharStorage`, I8.
    Char,
    /// `torch.ByteStorage`, U8.
    Byte,
    /// `torch.BoolStorage`, BOOL.
    Bool,
}

impl StorageType {
    /// Every storage class the reader knows.
    pub const ALL: [StorageType; 10] = [
        StorageType::Float,
        StorageType::Half,
        StorageType::BFloat16,
        StorageType::Double,
        StorageType::Long,
        StorageType::Int,
        StorageType::Short,
        StorageType::Char,
        StorageType::Byte,
        StorageType::Bool,
    ];

    /// The class named `name` in module `torch`, or `None`.
    #[must_use]
    pub fn parse(module: &str, name: &str) -> Option<StorageType> {
        if module != "torch" {
            return None;
        }
        StorageType::ALL.into_iter().find(|storage| storage.name() == name)
    }

    /// The class name as the stream spells it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            StorageType::Float => "FloatStorage",
            StorageType::Half => "HalfStorage",
            StorageType::BFloat16 => "BFloat16Storage",
            StorageType::Double => "DoubleStorage",
            StorageType::Long => "LongStorage",
            StorageType::Int => "IntStorage",
            StorageType::Short => "ShortStorage",
            StorageType::Char => "CharStorage",
            StorageType::Byte => "ByteStorage",
            StorageType::Bool => "BoolStorage",
        }
    }

    /// The element type the class holds.
    #[must_use]
    pub fn dtype(self) -> Dtype {
        match self {
            StorageType::Float => Dtype::F32,
            StorageType::Half => Dtype::F16,
            StorageType::BFloat16 => Dtype::BF16,
            StorageType::Double => Dtype::F64,
            StorageType::Long => Dtype::I64,
            StorageType::Int => Dtype::I32,
            StorageType::Short => Dtype::I16,
            StorageType::Char => Dtype::I8,
            StorageType::Byte => Dtype::U8,
            StorageType::Bool => Dtype::Bool,
        }
    }
}

impl fmt::Display for StorageType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "torch.{}", self.name())
    }
}

/// A storage the stream refers to through a persistent id: a typed run of
/// elements held in the archive entry `data/<key>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Storage {
    /// The storage class.
    pub storage_type: StorageType,
    /// The key, the archive entry's name under `data/`.
    pub key: String,
    /// Where the tensor was when it was saved (`cpu`, `cuda:0`); of no
    /// consequence to the bytes.
    pub location: String,
    /// The number of elements the storage holds.
    pub elements: usize,
}

/// One tensor of the dictionary, as the stream describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    /// The dictionary key.
    pub name: String,
    /// The storage the tensor views.
    pub storage: Storage,
    /// The first element inside the storage.
    pub offset: usize,
    /// The dimensions; empty for a scalar.
    pub shape: Vec<usize>,
    /// The stride per dimension, in elements.
    pub stride: Vec<usize>,
}

impl TensorDesc {
    /// The element type, the storage class's.
    #[must_use]
    pub fn dtype(&self) -> Dtype {
        self.storage.storage_type.dtype()
    }

    /// The number of elements, the product of the shape; `None` when it
    /// overflows.
    #[must_use]
    pub fn elements(&self) -> Option<usize> {
        self.shape.iter().try_fold(1usize, |product, &dimension| product.checked_mul(dimension))
    }

    /// Whether the stride is the row-major one of the shape, so that the
    /// elements lie in one run from the offset on. A dimension of extent 1
    /// may carry any stride, as it does in the reference library.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        if self.stride.len() != self.shape.len() {
            return false;
        }
        let mut expected = 1usize;
        for (&extent, &stride) in self.shape.iter().zip(&self.stride).rev() {
            if extent != 1 && stride != expected {
                return false;
            }
            expected = expected.saturating_mul(extent);
        }
        true
    }
}

/// The globals the reader interprets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Global {
    OrderedDict,
    RebuildTensorV2,
    RebuildParameter,
    Storage(StorageType),
}

impl Global {
    fn parse(module: &str, name: &str) -> Option<Global> {
        match (module, name) {
            ("collections", "OrderedDict") => Some(Global::OrderedDict),
            ("torch._utils", "_rebuild_tensor_v2") => Some(Global::RebuildTensorV2),
            ("torch._utils", "_rebuild_parameter") => Some(Global::RebuildParameter),
            _ => StorageType::parse(module, name).map(Global::Storage),
        }
    }

    fn name(self) -> String {
        match self {
            Global::OrderedDict => "collections.OrderedDict".to_string(),
            Global::RebuildTensorV2 => "torch._utils._rebuild_tensor_v2".to_string(),
            Global::RebuildParameter => "torch._utils._rebuild_parameter".to_string(),
            Global::Storage(storage) => storage.to_string(),
        }
    }
}

/// A view of a storage before it has a name: what `_rebuild_tensor_v2`
/// describes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct View {
    storage: Storage,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

/// A value of the stack machine.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Tuple(Vec<Value>),
    /// A dictionary with string keys, in insertion order.
    Dict(Vec<(String, Value)>),
    Global(Global),
    Storage(Storage),
    Tensor(Box<View>),
    Mark,
}

impl Value {
    fn kind(&self) -> &'static str {
        match self {
            Value::None => "None",
            Value::Bool(_) => "a boolean",
            Value::Int(_) => "an integer",
            Value::Str(_) => "a string",
            Value::Tuple(_) => "a tuple",
            Value::Dict(_) => "a dictionary",
            Value::Global(_) => "a global",
            Value::Storage(_) => "a storage",
            Value::Tensor(_) => "a tensor",
            Value::Mark => "the mark",
        }
    }
}

// The opcodes of the set, as `pickle` numbers them.
const PROTO: u8 = 0x80;
const STOP: u8 = b'.';
const EMPTY_DICT: u8 = b'}';
const EMPTY_TUPLE: u8 = b')';
const MARK: u8 = b'(';
const TUPLE: u8 = b't';
const TUPLE1: u8 = 0x85;
const TUPLE2: u8 = 0x86;
const TUPLE3: u8 = 0x87;
const SETITEM: u8 = b's';
const SETITEMS: u8 = b'u';
const BINUNICODE: u8 = b'X';
const BININT: u8 = b'J';
const BININT1: u8 = b'K';
const BININT2: u8 = b'M';
const LONG1: u8 = 0x8a;
const NEWTRUE: u8 = 0x88;
const NEWFALSE: u8 = 0x89;
const NONE: u8 = b'N';
const BINPUT: u8 = b'q';
const LONG_BINPUT: u8 = b'r';
const BINGET: u8 = b'h';
const LONG_BINGET: u8 = b'j';
const GLOBAL: u8 = b'c';
const BINPERSID: u8 = b'Q';
const REDUCE: u8 = b'R';
const BUILD: u8 = b'b';

/// The protocol `torch.save` writes.
const PROTOCOL: u8 = 2;

/// The name of any opcode of protocols 0 to 5, for the message that refuses
/// one outside the set; an unassigned byte has none.
fn opcode_name(opcode: u8) -> Option<&'static str> {
    Some(match opcode {
        b'(' => "MARK",
        b'.' => "STOP",
        b'0' => "POP",
        b'1' => "POP_MARK",
        b'2' => "DUP",
        b'F' => "FLOAT",
        b'I' => "INT",
        b'J' => "BININT",
        b'K' => "BININT1",
        b'L' => "LONG",
        b'M' => "BININT2",
        b'N' => "NONE",
        b'P' => "PERSID",
        b'Q' => "BINPERSID",
        b'R' => "REDUCE",
        b'S' => "STRING",
        b'T' => "BINSTRING",
        b'U' => "SHORT_BINSTRING",
        b'V' => "UNICODE",
        b'X' => "BINUNICODE",
        b'a' => "APPEND",
        b'b' => "BUILD",
        b'c' => "GLOBAL",
        b'd' => "DICT",
        b'}' => "EMPTY_DICT",
        b'e' => "APPENDS",
        b'g' => "GET",
        b'h' => "BINGET",
        b'i' => "INST",
        b'j' => "LONG_BINGET",
        b'l' => "LIST",
        b']' => "EMPTY_LIST",
        b'o' => "OBJ",
        b'p' => "PUT",
        b'q' => "BINPUT",
        b'r' => "LONG_BINPUT",
        b's' => "SETITEM",
        b't' => "TUPLE",
        b')' => "EMPTY_TUPLE",
        b'u' => "SETITEMS",
        b'G' => "BINFLOAT",
        0x80 => "PROTO",
        0x81 => "NEWOBJ",
        0x82 => "EXT1",
        0x83 => "EXT2",
        0x84 => "EXT4",
        0x85 => "TUPLE1",
        0x86 => "TUPLE2",
        0x87 => "TUPLE3",
        0x88 => "NEWTRUE",
        0x89 => "NEWFALSE",
        0x8a => "LONG1",
        0x8b => "LONG4",
        0x8c => "SHORT_BINUNICODE",
        0x8d => "BINUNICODE8",
        0x8e => "BINBYTES8",
        0x8f => "EMPTY_SET",
        0x90 => "ADDITEMS",
        0x91 => "FROZENSET",
        0x92 => "NEWOBJ_EX",
        0x93 => "STACK_GLOBAL",
        0x94 => "MEMOIZE",
        0x95 => "FRAME",
        0x96 => "BYTEARRAY8",
        0x97 => "NEXT_BUFFER",
        0x98 => "READONLY_BUFFER",
        b'B' => "BINBYTES",
        b'C' => "SHORT_BINBYTES",
        _ => return None,
    })
}

/// The stream, read byte by byte with every length checked.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], Error> {
        let end = self.pos.checked_add(n).filter(|&end| end <= self.bytes.len()).ok_or_else(|| {
            Error::format(format!(
                "pickle: {what} at byte {} needs {n} bytes and the stream ends at byte {}",
                self.pos,
                self.bytes.len()
            ))
        })?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self, what: &str) -> Result<u8, Error> {
        Ok(self.take(1, what)?[0])
    }

    fn u16(&mut self, what: &str) -> Result<u16, Error> {
        let bytes = self.take(2, what)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self, what: &str) -> Result<u32, Error> {
        let bytes = self.take(4, what)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn i32(&mut self, what: &str) -> Result<i32, Error> {
        let bytes = self.take(4, what)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// The bytes up to a newline, which is consumed, as text.
    fn line(&mut self, what: &str) -> Result<&'a str, Error> {
        let start = self.pos;
        let rest = &self.bytes[start..];
        let Some(length) = rest.iter().position(|&byte| byte == b'\n') else {
            return Err(Error::format(format!("pickle: {what} at byte {start} has no terminating newline")));
        };
        self.pos = start + length + 1;
        std::str::from_utf8(&rest[..length])
            .map_err(|_| Error::format(format!("pickle: {what} at byte {start} is not UTF-8")))
    }
}

/// The stack machine over the set.
struct Machine {
    stack: Vec<Value>,
    memo: Vec<Option<Value>>,
    /// A bound on the memo index: a stream of `n` bytes memoises at most
    /// `n` values, so an index beyond it is a damaged stream and not an
    /// allocation.
    memo_bound: usize,
}

impl Machine {
    fn pop(&mut self, at: usize, opcode: &str) -> Result<Value, Error> {
        self.stack.pop().ok_or_else(|| Error::format(format!("pickle: {opcode} at byte {at} finds the stack empty")))
    }

    /// Pops the values above the topmost mark, in order, and the mark.
    fn pop_to_mark(&mut self, at: usize, opcode: &str) -> Result<Vec<Value>, Error> {
        let mark = self
            .stack
            .iter()
            .rposition(|value| *value == Value::Mark)
            .ok_or_else(|| Error::format(format!("pickle: {opcode} at byte {at} finds no mark on the stack")))?;
        let items = self.stack.split_off(mark + 1);
        self.stack.pop();
        Ok(items)
    }

    fn put(&mut self, index: usize, at: usize) -> Result<(), Error> {
        if index >= self.memo_bound {
            return Err(Error::format(format!(
                "pickle: the memo index {index} at byte {at} exceeds what a stream of {} bytes can memoise",
                self.memo_bound
            )));
        }
        let value = self
            .stack
            .last()
            .cloned()
            .ok_or_else(|| Error::format(format!("pickle: BINPUT at byte {at} finds the stack empty")))?;
        if self.memo.len() <= index {
            self.memo.resize(index + 1, None);
        }
        self.memo[index] = Some(value);
        Ok(())
    }

    fn get(&mut self, index: usize, at: usize) -> Result<(), Error> {
        let value = self.memo.get(index).and_then(Option::as_ref).cloned().ok_or_else(|| {
            Error::format(format!("pickle: BINGET at byte {at} names memo {index}, which is not set"))
        })?;
        self.stack.push(value);
        Ok(())
    }
}

/// A non-negative integer of the stream as a count.
fn count(value: &Value, at: usize, what: &str) -> Result<usize, Error> {
    match value {
        Value::Int(number) => usize::try_from(*number)
            .map_err(|_| Error::format(format!("pickle: {what} at byte {at} is {number}, which is negative"))),
        other => Err(Error::format(format!("pickle: {what} at byte {at} is {}, not an integer", other.kind()))),
    }
}

/// A tuple of non-negative integers.
fn counts(value: &Value, at: usize, what: &str) -> Result<Vec<usize>, Error> {
    match value {
        Value::Tuple(items) => items.iter().map(|item| count(item, at, what)).collect(),
        other => Err(Error::format(format!("pickle: {what} at byte {at} is {}, not a tuple", other.kind()))),
    }
}

/// `BINPERSID`: the tuple `('storage', <class>, <key>, <location>,
/// <elements>)` as a [`Storage`].
fn persistent(value: Value, at: usize) -> Result<Storage, Error> {
    let refuse = |why: &str| Error::format(format!("pickle: the persistent id at byte {at} {why}"));
    let Value::Tuple(items) = value else {
        return Err(refuse("is not a tuple"));
    };
    let [Value::Str(tag), Value::Global(class), Value::Str(key), Value::Str(location), elements] = items.as_slice()
    else {
        return Err(refuse("is not ('storage', <storage class>, <key>, <location>, <elements>)"));
    };
    if tag != "storage" {
        return Err(refuse(&format!("is tagged \"{tag}\", not \"storage\"")));
    }
    let Global::Storage(storage_type) = class else {
        return Err(refuse(&format!("names {} where a storage class stands", class.name())));
    };
    let elements = count(elements, at, "the element count of the persistent id")?;
    Ok(Storage { storage_type: *storage_type, key: key.clone(), location: location.clone(), elements })
}

/// `REDUCE`: the callable applied to its arguments, for the three callables
/// the set has.
fn reduce(callable: &Value, arguments: Value, at: usize) -> Result<Value, Error> {
    let Value::Global(global) = callable else {
        return Err(Error::format(format!("pickle: REDUCE at byte {at} calls {}, not a global", callable.kind())));
    };
    let Value::Tuple(arguments) = arguments else {
        return Err(Error::format(format!(
            "pickle: REDUCE at byte {at} passes {} to {}, not a tuple",
            arguments.kind(),
            global.name()
        )));
    };
    let refuse = |why: &str| Error::format(format!("pickle: REDUCE at byte {at} calls {} {why}", global.name()));
    match global {
        Global::OrderedDict => {
            if !arguments.is_empty() {
                return Err(refuse(&format!("with {} arguments; a state dictionary passes none", arguments.len())));
            }
            Ok(Value::Dict(Vec::new()))
        }
        Global::RebuildTensorV2 => {
            if arguments.len() != 6 && arguments.len() != 7 {
                return Err(refuse(&format!(
                    "with {} arguments; it takes (storage, offset, shape, stride, requires_grad, hooks[, metadata])",
                    arguments.len()
                )));
            }
            let Value::Storage(storage) = &arguments[0] else {
                return Err(refuse(&format!("with {} as its storage", arguments[0].kind())));
            };
            let offset = count(&arguments[1], at, "the storage offset")?;
            let shape = counts(&arguments[2], at, "the shape")?;
            let stride = counts(&arguments[3], at, "the stride")?;
            if !matches!(arguments[4], Value::Bool(_)) {
                return Err(refuse(&format!("with {} as requires_grad", arguments[4].kind())));
            }
            if !matches!(arguments[5], Value::Dict(_)) {
                return Err(refuse(&format!("with {} as its hooks", arguments[5].kind())));
            }
            if shape.len() != stride.len() {
                return Err(refuse(&format!(
                    "with a shape of {} dimensions and a stride of {}",
                    shape.len(),
                    stride.len()
                )));
            }
            Ok(Value::Tensor(Box::new(View { storage: storage.clone(), offset, shape, stride })))
        }
        Global::RebuildParameter => {
            if arguments.len() != 3 {
                return Err(refuse(&format!(
                    "with {} arguments; it takes (tensor, requires_grad, hooks)",
                    arguments.len()
                )));
            }
            match arguments.into_iter().next() {
                Some(tensor @ Value::Tensor(_)) => Ok(tensor),
                Some(other) => Err(refuse(&format!("with {} as its tensor", other.kind()))),
                None => Err(refuse("with no tensor")),
            }
        }
        Global::Storage(_) => Err(refuse("as a function; a storage class stands only in a persistent id")),
    }
}

/// The value an opcode that pushes a literal pushes, read with its
/// operands; `None` for an opcode that is not one.
fn literal(opcode: u8, reader: &mut Reader<'_>, at: usize) -> Result<Option<Value>, Error> {
    let value = match opcode {
        EMPTY_DICT => Value::Dict(Vec::new()),
        EMPTY_TUPLE => Value::Tuple(Vec::new()),
        MARK => Value::Mark,
        NONE => Value::None,
        NEWTRUE => Value::Bool(true),
        NEWFALSE => Value::Bool(false),
        BININT => Value::Int(i64::from(reader.i32("BININT")?)),
        BININT1 => Value::Int(i64::from(reader.u8("BININT1")?)),
        BININT2 => Value::Int(i64::from(reader.u16("BININT2")?)),
        LONG1 => {
            let length = usize::from(reader.u8("LONG1")?);
            let digits = reader.take(length, "LONG1")?;
            if length > 8 {
                return Err(Error::format(format!(
                    "pickle: LONG1 at byte {at} holds {length} bytes, more than an integer of 64 bits"
                )));
            }
            let mut buffer = [0u8; 8];
            buffer[..length].copy_from_slice(digits);
            // Two's complement, little-endian: the sign extends from the
            // last byte written.
            if length > 0 && digits[length - 1] & 0x80 != 0 {
                buffer[length..].fill(0xff);
            }
            Value::Int(i64::from_le_bytes(buffer))
        }
        BINUNICODE => {
            let length = reader.u32("BINUNICODE")? as usize;
            let text = reader.take(length, "BINUNICODE")?;
            let text = std::str::from_utf8(text)
                .map_err(|_| Error::format(format!("pickle: BINUNICODE at byte {at} is not UTF-8")))?;
            Value::Str(text.to_string())
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

/// One opcode of the set that is not a literal, applied to the machine; any
/// opcode outside the set is refused here by name and position.
fn step(machine: &mut Machine, reader: &mut Reader<'_>, opcode: u8, at: usize) -> Result<(), Error> {
    match opcode {
        BINPUT => {
            let index = usize::from(reader.u8("BINPUT")?);
            machine.put(index, at)
        }
        LONG_BINPUT => {
            let index = reader.u32("LONG_BINPUT")? as usize;
            machine.put(index, at)
        }
        BINGET => {
            let index = usize::from(reader.u8("BINGET")?);
            machine.get(index, at)
        }
        LONG_BINGET => {
            let index = reader.u32("LONG_BINGET")? as usize;
            machine.get(index, at)
        }
        GLOBAL => {
            let module = reader.line("GLOBAL's module")?;
            let name = reader.line("GLOBAL's name")?;
            let Some(global) = Global::parse(module, name) else {
                return Err(Error::format(format!(
                    "pickle: GLOBAL at byte {at} names {module}.{name}, which a state dictionary does not use; the reader interprets collections.OrderedDict, torch._utils._rebuild_tensor_v2, torch._utils._rebuild_parameter and the torch storage classes, and executes none of them"
                )));
            };
            machine.stack.push(Value::Global(global));
            Ok(())
        }
        TUPLE => {
            let items = machine.pop_to_mark(at, "TUPLE")?;
            machine.stack.push(Value::Tuple(items));
            Ok(())
        }
        TUPLE1 | TUPLE2 | TUPLE3 => {
            let n = usize::from(opcode - TUPLE1 + 1);
            if machine.stack.len() < n {
                return Err(Error::format(format!(
                    "pickle: TUPLE{n} at byte {at} finds {} values on the stack",
                    machine.stack.len()
                )));
            }
            let items = machine.stack.split_off(machine.stack.len() - n);
            machine.stack.push(Value::Tuple(items));
            Ok(())
        }
        SETITEM => {
            let value = machine.pop(at, "SETITEM")?;
            let key = machine.pop(at, "SETITEM")?;
            set_items(machine, vec![key, value], at, "SETITEM")
        }
        SETITEMS => {
            let items = machine.pop_to_mark(at, "SETITEMS")?;
            set_items(machine, items, at, "SETITEMS")
        }
        BINPERSID => {
            let id = machine.pop(at, "BINPERSID")?;
            let storage = persistent(id, at)?;
            machine.stack.push(Value::Storage(storage));
            Ok(())
        }
        REDUCE => {
            let arguments = machine.pop(at, "REDUCE")?;
            let callable = machine.pop(at, "REDUCE")?;
            let value = reduce(&callable, arguments, at)?;
            machine.stack.push(value);
            Ok(())
        }
        BUILD => {
            let state = machine.pop(at, "BUILD")?;
            let target = machine.last(at, "BUILD")?;
            match (target, &state) {
                // The `_metadata` of an OrderedDict: module versions, no
                // tensor. Dropped.
                (Value::Dict(_), Value::Dict(_)) => Ok(()),
                (target, state) => Err(Error::format(format!(
                    "pickle: BUILD at byte {at} sets {} on {}; a state dictionary builds only a dictionary from a dictionary",
                    state.kind(),
                    target.kind()
                ))),
            }
        }
        other => {
            let name = opcode_name(other).map_or_else(|| "unassigned".to_string(), str::to_string);
            Err(Error::format(format!(
                "pickle: opcode 0x{other:02x} ({name}) at byte {at} is outside the set a state dictionary uses"
            )))
        }
    }
}

/// Reads `bytes`, the `data.pkl` entry, as a state dictionary and returns
/// its tensors in the dictionary's order (module header).
pub fn parse(bytes: &[u8]) -> Result<Vec<TensorDesc>, Error> {
    let mut reader = Reader { bytes, pos: 0 };
    let mut machine = Machine { stack: Vec::new(), memo: Vec::new(), memo_bound: bytes.len() };

    let at = reader.pos;
    if reader.u8("the first opcode")? != PROTO {
        return Err(Error::format("pickle: the stream does not start with PROTO"));
    }
    let protocol = reader.u8("PROTO")?;
    if protocol != PROTOCOL {
        return Err(Error::format(format!(
            "pickle: PROTO at byte {at} names protocol {protocol}; a state dictionary is written in protocol {PROTOCOL}"
        )));
    }

    let stop_at = loop {
        let at = reader.pos;
        let opcode = reader.u8("an opcode")?;
        if opcode == STOP {
            break at;
        }
        match literal(opcode, &mut reader, at)? {
            Some(value) => machine.stack.push(value),
            None => step(&mut machine, &mut reader, opcode, at)?,
        }
    };

    if machine.stack.len() != 1 {
        return Err(Error::format(format!(
            "pickle: STOP at byte {stop_at} leaves {} values on the stack, not one",
            machine.stack.len()
        )));
    }
    let Some(Value::Dict(entries)) = machine.stack.pop() else {
        return Err(Error::format("pickle: the stream's value is not a dictionary"));
    };
    if reader.pos != bytes.len() {
        return Err(Error::format(format!("pickle: {} bytes follow STOP at byte {stop_at}", bytes.len() - reader.pos)));
    }
    let mut tensors = Vec::with_capacity(entries.len());
    for (name, value) in entries {
        let Value::Tensor(view) = value else {
            return Err(Error::format(format!(
                "pickle: the dictionary holds {} under \"{name}\"; a state dictionary holds tensors",
                value.kind()
            )));
        };
        let View { storage, offset, shape, stride } = *view;
        tensors.push(TensorDesc { name, storage, offset, shape, stride });
    }
    Ok(tensors)
}

impl Machine {
    fn last(&mut self, at: usize, opcode: &str) -> Result<&mut Value, Error> {
        self.stack
            .last_mut()
            .ok_or_else(|| Error::format(format!("pickle: {opcode} at byte {at} finds the stack empty")))
    }
}

/// Adds the key-value pairs `items` to the dictionary on top of the stack.
fn set_items(machine: &mut Machine, items: Vec<Value>, at: usize, opcode: &str) -> Result<(), Error> {
    if !items.len().is_multiple_of(2) {
        return Err(Error::format(format!(
            "pickle: {opcode} at byte {at} has {} values above the mark, not pairs",
            items.len()
        )));
    }
    let target = machine.last(at, opcode)?;
    let Value::Dict(entries) = target else {
        return Err(Error::format(format!(
            "pickle: {opcode} at byte {at} sets items on {}, not a dictionary",
            target.kind()
        )));
    };
    let mut items = items.into_iter();
    while let (Some(key), Some(value)) = (items.next(), items.next()) {
        let Value::Str(key) = key else {
            return Err(Error::format(format!(
                "pickle: {opcode} at byte {at} uses {} as a key; a state dictionary's keys are strings",
                key.kind()
            )));
        };
        if entries.iter().any(|(known, _)| *known == key) {
            return Err(Error::format(format!("pickle: {opcode} at byte {at} sets \"{key}\" a second time")));
        }
        entries.push((key, value));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Code;

    #[test]
    fn every_storage_class_names_its_dtype() {
        for storage in StorageType::ALL {
            assert_eq!(StorageType::parse("torch", storage.name()), Some(storage));
            assert!(storage.dtype().element_size() > 0);
        }
        assert_eq!(StorageType::parse("torch", "QUInt8Storage"), None);
        assert_eq!(StorageType::parse("numpy", "FloatStorage"), None);
        assert_eq!(StorageType::Half.to_string(), "torch.HalfStorage");
    }

    #[test]
    fn contiguity_follows_the_row_major_stride() {
        let storage =
            Storage { storage_type: StorageType::Float, key: "0".into(), location: "cpu".into(), elements: 24 };
        let tensor = |shape: &[usize], stride: &[usize]| TensorDesc {
            name: "t".into(),
            storage: storage.clone(),
            offset: 0,
            shape: shape.to_vec(),
            stride: stride.to_vec(),
        };
        assert!(tensor(&[2, 3, 4], &[12, 4, 1]).is_contiguous());
        assert!(tensor(&[], &[]).is_contiguous(), "a scalar");
        assert!(tensor(&[1, 4], &[7, 1]).is_contiguous(), "a dimension of one takes any stride");
        assert!(!tensor(&[2, 3, 4], &[1, 2, 6]).is_contiguous(), "column-major");
        assert!(!tensor(&[4, 2], &[1, 4]).is_contiguous(), "transposed");
        assert!(!tensor(&[2, 3], &[6, 1]).is_contiguous(), "a sliced view");
        assert!(!tensor(&[2, 3], &[3]).is_contiguous(), "stride of another rank");
        assert_eq!(tensor(&[2, 3, 4], &[12, 4, 1]).elements(), Some(24));
        assert_eq!(tensor(&[usize::MAX, 2], &[2, 1]).elements(), None);
        assert_eq!(tensor(&[], &[]).dtype(), Dtype::F32);
    }

    #[test]
    fn a_stream_outside_the_set_is_refused_by_opcode_and_position() {
        let error = parse(&[0x80, 2, b']', b'.']).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert_eq!(
            error.reason(),
            "pickle: opcode 0x5d (EMPTY_LIST) at byte 2 is outside the set a state dictionary uses"
        );
        let error = parse(&[0x80, 2, 0xff, b'.']).unwrap_err();
        assert_eq!(
            error.reason(),
            "pickle: opcode 0xff (unassigned) at byte 2 is outside the set a state dictionary uses"
        );
        let error = parse(&[0x80, 3, b'}', b'.']).unwrap_err();
        assert!(error.reason().contains("protocol 3"), "{error}");
        let error = parse(b"}.").unwrap_err();
        assert!(error.reason().contains("does not start with PROTO"), "{error}");
        let error = parse(&[0x80, 2, b'}']).unwrap_err();
        assert!(error.reason().contains("stream ends at byte 3"), "{error}");
    }

    #[test]
    fn a_global_outside_the_set_is_refused_by_name_and_position() {
        let mut stream = vec![0x80, 2, b'}'];
        stream.push(b'c');
        stream.extend_from_slice(b"os\nsystem\n");
        stream.push(b'.');
        let error = parse(&stream).unwrap_err();
        assert_eq!(error.code(), Code::Format);
        assert!(
            error
                .reason()
                .starts_with("pickle: GLOBAL at byte 3 names os.system, which a state dictionary does not use"),
            "{error}"
        );
        assert!(error.reason().contains("executes none of them"), "{error}");
    }

    #[test]
    fn an_empty_dictionary_parses_to_no_tensor() {
        assert_eq!(parse(&[0x80, 2, b'}', b'q', 0, b'.']).unwrap_or_else(|error| panic!("{error}")), []);
        let error = parse(&[0x80, 2, b'}', b'}', b'.']).unwrap_err();
        assert!(error.reason().contains("leaves 2 values"), "{error}");
        let error = parse(&[0x80, 2, b')', b'.']).unwrap_err();
        assert!(error.reason().contains("not a dictionary"), "{error}");
        let error = parse(&[0x80, 2, b'}', b'.', 0]).unwrap_err();
        assert!(error.reason().contains("1 bytes follow STOP"), "{error}");
    }

    #[test]
    fn long1_reads_two_s_complement() {
        let value = |digits: &[u8]| {
            let mut stream = vec![0x80, 2, b'}', b'(', b'X', 1, 0, 0, 0, b'k', 0x8a, digits.len() as u8];
            stream.extend_from_slice(digits);
            stream.extend_from_slice(b"u.");
            stream
        };
        // The value lands under the key and is refused as a non-tensor, so the
        // integer is read through the message.
        let error = parse(&value(&[0xff])).unwrap_err();
        assert!(error.reason().contains("holds an integer under \"k\""), "{error}");
        let error = parse(&value(&[0; 9])).unwrap_err();
        assert!(error.reason().contains("more than an integer of 64 bits"), "{error}");
    }
}
