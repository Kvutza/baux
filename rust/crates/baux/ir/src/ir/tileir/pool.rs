//! Interning pools (strings, wire types, constants) and per-module state.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::version::TileIrVersion;
use super::wire::{TypeTag, write_varint};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum WireType {
    Scalar(TypeTag),
    Ptr(TypeTag),
    PtrTile(TypeTag, Vec<i64>),
    Tile(TypeTag, Vec<i64>),
    TensorView {
        elem: TypeTag,
        shape: Vec<i64>,
        strides: Vec<i64>,
    },
    PartView {
        tile: Vec<i32>,
        elem: TypeTag,
        shape: Vec<i64>,
        strides: Vec<i64>,
        map: Vec<i32>,
        pad: Option<u8>,
    },
    Func {
        inputs: Vec<WireType>,
        results: Vec<WireType>,
    },
    Token,
}

#[derive(Default)]
pub(super) struct StringPool {
    pub(super) list: Vec<String>,
    index: BTreeMap<String, u64>,
}

impl StringPool {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn intern(&mut self, s: &str) -> u64 {
        if let Some(&idx) = self.index.get(s) {
            return idx;
        }
        let idx = self.list.len() as u64;
        let owned = String::from(s);
        self.index.insert(owned.clone(), idx);
        self.list.push(owned);
        idx
    }
}

#[derive(Default)]
pub(super) struct TypePool {
    pub(super) list: Vec<WireType>,
    index: BTreeMap<WireType, u64>,
}

impl TypePool {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn intern(&mut self, ty: &WireType) -> u64 {
        if let Some(&idx) = self.index.get(ty) {
            return idx;
        }
        self.register_deps(ty);
        let idx = self.list.len() as u64;
        self.index.insert(ty.clone(), idx);
        self.list.push(ty.clone());
        idx
    }

    fn register_deps(&mut self, ty: &WireType) {
        match ty {
            WireType::Ptr(s) | WireType::Tile(s, _) => {
                self.intern(&WireType::Scalar(*s));
            }
            WireType::PtrTile(s, _) => {
                self.intern(&WireType::Ptr(*s));
            }
            WireType::TensorView { elem, .. } => {
                self.intern(&WireType::Scalar(*elem));
            }
            WireType::PartView {
                elem,
                shape,
                strides,
                ..
            } => {
                let tv = WireType::TensorView {
                    elem: *elem,
                    shape: shape.clone(),
                    strides: strides.clone(),
                };
                self.intern(&tv);
            }
            WireType::Func { inputs, results } => {
                for inp in inputs {
                    self.intern(inp);
                }
                for res in results {
                    self.intern(res);
                }
            }
            WireType::Scalar(_) | WireType::Token => {}
        }
    }

    pub(super) fn lookup(&self, ty: &WireType) -> u64 {
        self.index[ty]
    }
}

pub(super) struct ConstPool {
    pub(super) entries: Vec<Vec<u8>>,
    index: BTreeMap<Vec<u8>, u64>,
}

impl ConstPool {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: BTreeMap::new(),
        }
    }

    pub(super) fn add(&mut self, raw: &[u8]) -> u64 {
        if let Some(&idx) = self.index.get(raw) {
            return idx;
        }
        let mut entry = Vec::with_capacity(raw.len() + 2);
        write_varint(&mut entry, raw.len() as u64);
        entry.extend_from_slice(raw);
        let idx = self.entries.len() as u64;
        self.index.insert(raw.to_vec(), idx);
        self.entries.push(entry);
        idx
    }
}

pub(super) struct ModuleState {
    pub(super) ver: TileIrVersion,
    pub(super) strings: StringPool,
    pub(super) types: TypePool,
    pub(super) consts: ConstPool,
    pub(super) debug: Vec<Vec<u64>>,
}

impl ModuleState {
    pub(super) fn new(ver: TileIrVersion) -> Self {
        Self {
            ver,
            strings: StringPool::new(),
            types: TypePool::new(),
            consts: ConstPool::new(),
            debug: Vec::new(),
        }
    }

    pub(super) fn begin_fn(&mut self) -> u64 {
        self.debug.push(vec![0u64]);
        self.debug.len() as u64
    }

    pub(super) fn record_op(&mut self) {
        if let Some(ids) = self.debug.last_mut() {
            ids.push(0u64);
        }
    }
}
