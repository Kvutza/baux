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
    let raw = artifact::blake3::hash(bytes);
    let mut out = String::with_capacity(64);
    for b in raw {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

// Component labels follow the same naming convention as component.bzl.
macro_rules! component {
    ($root:literal, $name:literal, $deps:expr) => {
        CrateSpec {
            name: $name,
            ident: $name,
            src_dir: concat!("rust/crates/", $root, "/", $name, "/src"),
            lib_target: concat!("//rust/crates/", $root, "/", $name, ":", $name),
            test_target: concat!("//rust/crates/", $root, "/", $name, ":", $name, "-unit"),
            macos_only: false,
            deps: $deps,
        }
    };
}

/// Canonical shallow workspace crate registry (ordered topologically).
pub const CRATES: &[CrateSpec] = &[
    CrateSpec {
        name: "baux-semantics",
        ident: "semantics",
        src_dir: "rust/crates/baux/semantics/src",
        lib_target: "//rust/crates/baux/semantics:semantics",
        test_target: "//rust/crates/baux/semantics:semantics-unit",
        macos_only: false,
        deps: &[],
    },
    component!("baux/ir", "decode", &[]),
    component!("baux/ir", "uop", &["baux-semantics"]),
    component!("baux/ir", "belief", &["uop"]),
    component!("baux/ir", "cpu", &["baux-semantics", "uop"]),
    component!("baux/ir", "egraph", &["uop"]),
    component!("baux/ir", "hardcaml", &["uop"]),
    component!("baux/ir", "hlo", &["uop"]),
    component!("baux/ir", "implpool", &["baux-semantics", "uop"]),
    component!("baux/ir", "layout", &["uop"]),
    component!("baux/ir", "ops", &["uop"]),
    component!("baux/ir", "plan", &["baux-semantics", "uop"]),
    component!(
        "baux/ir",
        "tiles",
        &["egraph", "layout", "baux-semantics", "uop"]
    ),
    component!("baux/ir", "bo", &["plan", "baux-semantics", "uop"]),
    component!(
        "baux/ir",
        "executor",
        &["cpu", "plan", "baux-semantics", "uop"]
    ),
    component!(
        "baux/ir",
        "fuse",
        &["egraph", "plan", "baux-semantics", "uop"]
    ),
    component!("baux/ir", "krig", &["ops", "plan", "baux-semantics", "uop"]),
    component!("baux/ir", "schedule", &["baux-semantics", "tiles", "uop"]),
    component!("baux/ir", "tilebc", &["tiles", "uop"]),
    component!("baux/ir", "tileir", &["layout", "tilebc", "tiles", "uop"]),
    component!(
        "baux/ir",
        "synth",
        &[
            "executor",
            "fuse",
            "ops",
            "plan",
            "schedule",
            "baux-semantics",
            "uop"
        ]
    ),
    CrateSpec {
        name: "baux-ir",
        ident: "ir",
        src_dir: "rust/crates/baux/ir/src",
        lib_target: "//rust/crates/baux/ir:ir",
        test_target: "//rust/crates/baux/ir:ir-unit",
        macos_only: false,
        deps: &[
            "belief",
            "bo",
            "cpu",
            "decode",
            "egraph",
            "executor",
            "fuse",
            "hardcaml",
            "hlo",
            "implpool",
            "krig",
            "layout",
            "ops",
            "plan",
            "schedule",
            "baux-semantics",
            "synth",
            "tileir",
            "tiles",
            "uop",
        ],
    },
    component!("baux/bayesop", "boexec", &["baux-semantics"]),
    component!(
        "baux/bayesop",
        "boops",
        &["boexec", "executor", "ops", "plan", "uop", "baux-semantics"]
    ),
    component!(
        "baux/bayesop",
        "bolow",
        &[
            "baux-semantics",
            "belief",
            "boexec",
            "executor",
            "ops",
            "plan",
            "uop"
        ]
    ),
    component!(
        "baux/bayesop",
        "bodense",
        &[
            "baux-semantics",
            "belief",
            "boexec",
            "bolow",
            "executor",
            "fuse",
            "ops",
            "plan",
            "synth",
            "uop"
        ]
    ),
    component!(
        "baux/bayesop",
        "bostream",
        &[
            "baux-semantics",
            "belief",
            "bodense",
            "boexec",
            "bolow",
            "executor",
            "ops",
            "plan",
            "uop"
        ]
    ),
    component!(
        "baux/bayesop",
        "bomhc",
        &[
            "baux-semantics",
            "belief",
            "bo",
            "bodense",
            "boexec",
            "bolow",
            "executor",
            "ops",
            "plan",
            "synth",
            "uop"
        ]
    ),
    CrateSpec {
        name: "baux-bayesop",
        ident: "bayesop",
        src_dir: "rust/crates/baux/bayesop/src",
        lib_target: "//rust/crates/baux/bayesop:bayesop",
        test_target: "//rust/crates/baux/bayesop:bayesop-unit",
        macos_only: false,
        deps: &[
            "baux-semantics",
            "bodense",
            "boexec",
            "bolow",
            "bomhc",
            "bostream",
        ],
    },
    component!("baux/artifact", "wire", &[]),
    component!("baux/artifact", "artcore", &["baux-semantics", "wire"]),
    CrateSpec {
        name: "baux-artifact",
        ident: "artifact",
        src_dir: "rust/crates/baux/artifact/src",
        lib_target: "//rust/crates/baux/artifact:artifact",
        test_target: "//rust/crates/baux/artifact:artifact-unit",
        macos_only: false,
        deps: &["artcore", "baux-semantics", "wire"],
    },
    CrateSpec {
        name: "baux-neighbor-index",
        ident: "index",
        src_dir: "rust/crates/baux/neighbor-index/src",
        lib_target: "//rust/crates/baux/neighbor-index:neighbor-index",
        test_target: "//rust/crates/baux/neighbor-index:neighbor-index-unit",
        macos_only: false,
        deps: &["wire"],
    },
    CrateSpec {
        name: "baux-portable",
        ident: "portable",
        src_dir: "rust/crates/baux/portable/src",
        lib_target: "//rust/crates/baux/portable:portable",
        test_target: "//rust/crates/baux/portable:portable-unit",
        macos_only: true,
        deps: &["baux-semantics", "executor", "hlo", "plan", "synth", "uop"],
    },
    component!("baux", "leaf", &["baux-semantics"]),
    component!(
        "baux",
        "optcore",
        &["artcore", "baux-neighbor-index", "baux-semantics", "leaf"]
    ),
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
            "leaf",
            "optcore",
            "baux-artifact",
            "baux-neighbor-index",
            "baux-portable",
        ],
    },
    CrateSpec {
        name: "metalopt",
        ident: "metalopt",
        src_dir: "rust/crates/baux/metalopt/src",
        lib_target: "//rust/crates/baux/metalopt:metalopt",
        test_target: "//rust/crates/baux/metalopt:metalopt-metal",
        macos_only: true,
        deps: &["baux", "baux-semantics", "bo", "tiles"],
    },
    CrateSpec {
        name: "baux-engine",
        ident: "engine",
        src_dir: "rust/crates/baux/engine/src",
        lib_target: "//rust/crates/baux/engine:engine",
        test_target: "//rust/crates/baux/engine:engine-unit",
        macos_only: false,
        deps: &["baux", "baux-artifact", "metalopt", "baux-semantics"],
    },
    component!(
        "baux/autotune",
        "tunecore",
        &["artcore", "baux", "baux-engine", "baux-semantics"]
    ),
    CrateSpec {
        name: "baux-autotune",
        ident: "autotune",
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
            "tunecore",
        ],
    },
    CrateSpec {
        name: "baux-tooling",
        ident: "tooling",
        src_dir: "rust/crates/tooling/src",
        lib_target: "//rust/crates/tooling:tooling",
        test_target: "//rust/crates/tooling:tooling-unit",
        macos_only: false,
        deps: &["baux-artifact"],
    },
    CrateSpec {
        name: "baux-tokamak",
        ident: "tokamak",
        src_dir: "rust/crates/tokamak/src",
        lib_target: "//rust/crates/tokamak:tokamak",
        test_target: "//rust/crates/tokamak:tokamak-unit",
        macos_only: false,
        deps: &["baux"],
    },
    component!("fbt", "fbtcore", &["wire"]),
    CrateSpec {
        name: "baux-fbt",
        ident: "fbt",
        src_dir: "rust/crates/fbt/src",
        lib_target: "//rust/crates/fbt:fbt",
        test_target: "//rust/crates/fbt:fbt-unit",
        macos_only: false,
        deps: &["baux", "baux-ir", "metalopt", "fbtcore"],
    },
    CrateSpec {
        name: "baux-properties",
        ident: "properties",
        src_dir: "rust/crates/properties/src",
        lib_target: "//rust/crates/properties:properties-unit",
        test_target: "//rust/crates/properties:properties-unit",
        macos_only: false,
        deps: &["baux", "baux-fbt", "baux-tokamak"],
    },
    CrateSpec {
        name: "baux-corpus",
        ident: "corpus",
        src_dir: "rust/crates/corpus/src",
        lib_target: "//rust/crates/corpus:corpus",
        test_target: "//rust/crates/corpus:corpus-test",
        macos_only: false,
        deps: &["baux"],
    },
    CrateSpec {
        name: "baux-cuda-device",
        ident: "cudadev",
        src_dir: "rust/crates/cuda/device/src",
        lib_target: "//rust/crates/cuda:baux-cuda-device",
        test_target: "//rust/crates/cuda:baux-cuda-device",
        macos_only: false,
        deps: &["baux-semantics"],
    },
    CrateSpec {
        name: "baux-cuda",
        ident: "cuda",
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
        ident: "bx",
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
            "metalopt",
        ],
    },
    CrateSpec {
        name: "baux-modal",
        ident: "modal",
        src_dir: "rust/crates/modal-runner/src",
        lib_target: "//rust/crates/modal-runner:baux-modal",
        test_target: "//rust/crates/modal-runner:baux-modal",
        macos_only: false,
        deps: &["baux"],
    },
    CrateSpec {
        name: "baux-cli",
        ident: "cli",
        src_dir: "rust/crates/cli/src",
        lib_target: "//rust/crates/cli:baux",
        test_target: "//rust/crates/cli:baux-test",
        macos_only: false,
        deps: &[
            "baux",
            "baux-engine",
            "metalopt",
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
