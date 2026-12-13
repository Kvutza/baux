//! Core value types and workspace crate registry for self-adjusting builds
//! grounded in `[ABBA21]` (SPAA 2021) and `[ABH02]` (POPL 2002).

use deser::{Deserialize, Serialize};

/// 32-byte BLAKE3 digest represented as lowercase hex for portable storage.
pub type Digest = String;

/// Canonical workspace crate metadata used by the RSP dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateSpec {
    pub name: &'static str,
    pub ident: &'static str,
    pub src_dir: &'static str,
    pub lib_target: &'static str,
    pub test_target: &'static str,
    pub macos_only: bool,
    pub deps: &'static [&'static str],
}

/// Top-level or inherent Rust declaration category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ItemKind {
    Fn,
    Struct,
    Enum,
    Trait,
    Type,
    Const,
    Static,
    Mod,
    Macro,
}

/// Visibility level governing cross-crate early-cutoff boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ItemVis {
    Private,
    Crate,
    Public,
}

/// One write-once modifiable item in the RSP computation trace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemNode {
    pub id: String,
    pub name: String,
    pub mod_path: String,
    pub kind: ItemKind,
    pub vis: ItemVis,
    pub owner: String,
    pub flags: u16,
    pub sig_hash: Digest,
    pub body_hash: Digest,
    pub start: usize,
    pub end: usize,
    pub reads: Vec<String>,
}

/// Bit flags packed on [`ItemNode::flags`] to avoid boolean parameter bloat.
pub const FLAG_TEST: u16 = 1 << 0;
pub const FLAG_IGNORE: u16 = 1 << 1;
pub const FLAG_UNSAFE: u16 = 1 << 2;
pub const FLAG_GENERIC: u16 = 1 << 3;
pub const FLAG_CFGTEST: u16 = 1 << 4;
pub const FLAG_IMPL: u16 = 1 << 5;
pub const FLAG_CONSTFN: u16 = 1 << 6;

impl ItemNode {
    pub fn is_test(&self) -> bool {
        (self.flags & FLAG_TEST) != 0
    }

    pub fn is_ignored(&self) -> bool {
        (self.flags & FLAG_IGNORE) != 0
    }

    pub fn is_unsafe(&self) -> bool {
        (self.flags & FLAG_UNSAFE) != 0
    }

    pub fn is_generic(&self) -> bool {
        (self.flags & FLAG_GENERIC) != 0
    }

    pub fn in_cfgtest(&self) -> bool {
        (self.flags & FLAG_CFGTEST) != 0
    }

    pub fn in_impl(&self) -> bool {
        (self.flags & FLAG_IMPL) != 0
    }

    pub fn is_constfn(&self) -> bool {
        (self.flags & FLAG_CONSTFN) != 0
    }

    /// Exact `libtest` filter name (`mod_path::name` or `name`).
    pub fn test_filter(&self) -> String {
        if self.mod_path.is_empty() {
            self.name.clone()
        } else {
            format!("{}::{}", self.mod_path, self.name)
        }
    }
}

/// Persisted snapshot of one Rust source file and its embedded assets.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSnap {
    pub rel_path: String,
    pub crate_name: String,
    pub mod_prefix: String,
    pub mtime_ns: u64,
    pub byte_len: u64,
    pub env_hash: Digest,
    pub flags: u8,
    pub uses: Vec<String>,
    pub items: Vec<ItemNode>,
    pub assets: Vec<(String, Digest)>,
}

/// File-level flags packed on [`FileSnap::flags`].
pub const FILE_MACRO: u8 = 1 << 0;
pub const FILE_LINEMACRO: u8 = 1 << 1;

impl FileSnap {
    pub fn has_macros(&self) -> bool {
        (self.flags & FILE_MACRO) != 0
    }

    pub fn has_linemacro(&self) -> bool {
        (self.flags & FILE_LINEMACRO) != 0
    }
}

/// Acar change-propagation execution regime for one crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Regime {
    /// Span-free AST and asset digests match verified snapshot: 0 work.
    Cutoff,
    /// Closed pure free-function body edit: micro-crate overlay vs prebuilt
    /// rlib.
    Patch,
    /// Shallow Buck2 crate rebuild + exact affected test readers `R_delta`.
    Select,
    /// Full crate test target fallback (macros, manifests, or broad edits).
    Full,
}

impl Regime {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Cutoff => "cutoff",
            Self::Patch => "patch",
            Self::Select => "select",
            Self::Full => "full",
        }
    }
}

/// Planned self-adjusting verification step for one workspace crate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub crate_name: String,
    pub lib_target: String,
    pub test_target: String,
    pub regime: Regime,
    pub reason: String,
    pub dirty_files: Vec<String>,
    pub dirty_items: Vec<String>,
    pub closure_fns: Vec<String>,
    pub tests: Vec<String>,
    pub total_tests: usize,
    pub pub_changed: bool,
}

/// Measured timing breakdown of one self-adjusting verification step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepReport {
    pub crate_name: String,
    pub regime: Regime,
    pub reason: String,
    pub tests_run: usize,
    pub total_tests: usize,
    pub compile_ms: u64,
    pub exec_ms: u64,
    pub ok: bool,
}

/// Aggregate report returned by `sac verify`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunReport {
    pub scan_ms: u64,
    pub diff_ms: u64,
    pub total_ms: u64,
    pub steps: Vec<StepReport>,
}

/// Compute lowercase hex BLAKE3 digest of `bytes`.
pub fn hash_bytes(bytes: &[u8]) -> Digest {
    let raw = baux_artifact::blake3::hash(bytes);
    let mut out = String::with_capacity(64);
    for b in raw {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Canonical shallow workspace crate registry (ordered topologically).
pub const CRATES: &[CrateSpec] = &[
    CrateSpec {
        name: "baux-semantics",
        ident: "baux_semantics",
        src_dir: "rust/crates/baux/semantics/src",
        lib_target: "//rust/crates/baux/semantics:semantics",
        test_target: "//rust/crates/baux/semantics:semantics-unit",
        macos_only: false,
        deps: &[],
    },
    CrateSpec {
        name: "baux-ir",
        ident: "baux_ir",
        src_dir: "rust/crates/baux/ir/src",
        lib_target: "//rust/crates/baux/ir:ir",
        test_target: "//rust/crates/baux/ir:ir-unit",
        macos_only: false,
        deps: &["baux-semantics"],
    },
    CrateSpec {
        name: "baux-bayesop",
        ident: "baux_bayesop",
        src_dir: "rust/crates/baux/bayesop/src",
        lib_target: "//rust/crates/baux/bayesop:bayesop",
        test_target: "//rust/crates/baux/bayesop:bayesop-unit",
        macos_only: false,
        deps: &["baux-semantics", "baux-ir"],
    },
    CrateSpec {
        name: "baux-artifact",
        ident: "baux_artifact",
        src_dir: "rust/crates/baux/artifact/src",
        lib_target: "//rust/crates/baux/artifact:artifact",
        test_target: "//rust/crates/baux/artifact:artifact-unit",
        macos_only: false,
        deps: &["baux-semantics"],
    },
    CrateSpec {
        name: "baux-neighbor-index",
        ident: "baux_neighbor_index",
        src_dir: "rust/crates/baux/neighbor-index/src",
        lib_target: "//rust/crates/baux/neighbor-index:neighbor-index",
        test_target: "//rust/crates/baux/neighbor-index:neighbor-index-unit",
        macos_only: false,
        deps: &["baux-artifact"],
    },
    CrateSpec {
        name: "baux-portable",
        ident: "baux_portable",
        src_dir: "rust/crates/baux/portable/src",
        lib_target: "//rust/crates/baux/portable:portable",
        test_target: "//rust/crates/baux/portable:portable-unit",
        macos_only: true,
        deps: &["baux-semantics", "baux-ir"],
    },
    CrateSpec {
        name: "baux",
        ident: "baux",
        src_dir: "rust/crates/baux/src",
        lib_target: "//rust/crates/baux:baux",
        test_target: "//rust/crates/baux:baux-unit",
        macos_only: false,
        deps: &[
            "baux-semantics",
            "baux-ir",
            "baux-artifact",
            "baux-neighbor-index",
            "baux-portable",
        ],
    },
    CrateSpec {
        name: "baux-resident",
        ident: "baux_resident",
        src_dir: "rust/crates/baux/resident/src",
        lib_target: "//rust/crates/baux/resident:resident",
        test_target: "//rust/crates/baux/resident:resident-metal",
        macos_only: true,
        deps: &[
            "baux",
            "baux-artifact",
            "baux-ir",
            "baux-portable",
            "baux-semantics",
        ],
    },
    CrateSpec {
        name: "baux-engine",
        ident: "baux_engine",
        src_dir: "rust/crates/baux/engine/src",
        lib_target: "//rust/crates/baux/engine:engine",
        test_target: "//rust/crates/baux/engine:engine-unit",
        macos_only: false,
        deps: &["baux", "baux-artifact", "baux-resident", "baux-semantics"],
    },
    CrateSpec {
        name: "baux-autotune",
        ident: "baux_autotune",
        src_dir: "rust/crates/baux/autotune/src",
        lib_target: "//rust/crates/baux/autotune:autotune",
        test_target: "//rust/crates/baux/autotune:autotune-unit",
        macos_only: false,
        deps: &[
            "baux",
            "baux-artifact",
            "baux-bayesop",
            "baux-engine",
            "baux-ir",
            "baux-neighbor-index",
            "baux-semantics",
        ],
    },
    CrateSpec {
        name: "baux-tooling",
        ident: "baux_tooling",
        src_dir: "rust/crates/tooling/src",
        lib_target: "//rust/crates/tooling:tooling",
        test_target: "//rust/crates/tooling:tooling-unit",
        macos_only: false,
        deps: &["baux-artifact"],
    },
    CrateSpec {
        name: "baux-tokamak",
        ident: "baux_tokamak",
        src_dir: "rust/crates/tokamak/src",
        lib_target: "//rust/crates/tokamak:tokamak",
        test_target: "//rust/crates/tokamak:tokamak-unit",
        macos_only: false,
        deps: &["baux"],
    },
    CrateSpec {
        name: "baux-fbt",
        ident: "baux_fbt",
        src_dir: "rust/crates/fbt/src",
        lib_target: "//rust/crates/fbt:fbt",
        test_target: "//rust/crates/fbt:fbt-unit",
        macos_only: false,
        deps: &["baux", "baux-ir", "baux-resident"],
    },
    CrateSpec {
        name: "baux-properties",
        ident: "baux_properties",
        src_dir: "rust/crates/properties/src",
        lib_target: "//rust/crates/properties:properties-unit",
        test_target: "//rust/crates/properties:properties-unit",
        macos_only: false,
        deps: &["baux", "baux-fbt", "baux-tokamak"],
    },
    CrateSpec {
        name: "baux-corpus",
        ident: "baux_corpus",
        src_dir: "rust/crates/corpus/src",
        lib_target: "//rust/crates/corpus:corpus",
        test_target: "//rust/crates/corpus:corpus-test",
        macos_only: false,
        deps: &["baux"],
    },
    CrateSpec {
        name: "baux-cuda-device",
        ident: "baux_cuda_device",
        src_dir: "rust/crates/cuda/device/src",
        lib_target: "//rust/crates/cuda:baux-cuda-device",
        test_target: "//rust/crates/cuda:baux-cuda-device",
        macos_only: false,
        deps: &["baux-semantics"],
    },
    CrateSpec {
        name: "baux-cuda",
        ident: "baux_cuda",
        src_dir: "rust/crates/cuda/src",
        lib_target: "//rust/crates/cuda:baux-cuda",
        test_target: "//rust/crates/cuda:baux-cuda",
        macos_only: false,
        deps: &[
            "baux",
            "baux-artifact",
            "baux-bayesop",
            "baux-cuda-device",
            "baux-ir",
            "baux-semantics",
        ],
    },
    CrateSpec {
        name: "baux-py",
        ident: "baux_rust",
        src_dir: "rust/crates/baux-py/src",
        lib_target: "//rust/crates/baux-py:baux-py",
        test_target: "//rust/crates/baux-py:baux-py",
        macos_only: false,
        deps: &[
            "baux",
            "baux-autotune",
            "baux-bayesop",
            "baux-cuda",
            "baux-engine",
            "baux-fbt",
            "baux-ir",
            "baux-resident",
        ],
    },
    CrateSpec {
        name: "baux-modal",
        ident: "baux_modal",
        src_dir: "rust/crates/modal-runner/src",
        lib_target: "//rust/crates/modal-runner:baux-modal",
        test_target: "//rust/crates/modal-runner:baux-modal",
        macos_only: false,
        deps: &["baux"],
    },
    CrateSpec {
        name: "baux-cli",
        ident: "baux_cli",
        src_dir: "rust/crates/cli/src",
        lib_target: "//rust/crates/cli:baux",
        test_target: "//rust/crates/cli:baux-test",
        macos_only: false,
        deps: &[
            "baux",
            "baux-engine",
            "baux-resident",
            "baux-tokamak",
            "baux-tooling",
        ],
    },
];

/// Look up a crate specification by name or short alias.
pub fn find_crate(name: &str) -> Option<&'static CrateSpec> {
    CRATES.iter().find(|c| {
        c.name == name || c.ident == name || c.name.strip_prefix("baux-").is_some_and(|s| s == name)
    })
}
