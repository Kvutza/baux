"""Generated from Cargo metadata by admin/tools/build-parity --sync. Do not edit."""

ARTCORE_CRATES = ["deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "sha2"]

ARTCORE_TEST_CRATES = ["deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "sha2", "tempfile"]

ARTCORE_PROGRAMS = [
]

BAUX_CRATES = ["anstream", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "rand", "rayon", "redb", "sha2", "sobol", "thiserror"]

BAUX_TEST_CRATES = ["anstream", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"]

BAUX_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "enn_posterior",
        "crate": "enn_posterior",
        "root": "examples/enn_posterior.rs",
        "crate_deps": ["anstream", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/artifact/wire", "baux/ir/bo", "baux/ir/msl", "baux/ir/uop", "baux/leaf", "baux/neighbor-index", "baux/optcore", "baux/semantics"],
        "required_features": [],
    },
    {
        "version": "0.0.8",
        "name": "knn_bench",
        "crate": "knn_bench",
        "root": "examples/knn_bench.rs",
        "crate_deps": ["anstream", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/artifact/wire", "baux/ir/bo", "baux/ir/msl", "baux/ir/uop", "baux/leaf", "baux/neighbor-index", "baux/optcore", "baux/semantics"],
        "required_features": ["metal"],
    },
    {
        "version": "0.0.8",
        "name": "posterior_bench",
        "crate": "posterior_bench",
        "root": "examples/posterior_bench.rs",
        "crate_deps": ["anstream", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/artifact/wire", "baux/ir/bo", "baux/ir/msl", "baux/ir/uop", "baux/leaf", "baux/neighbor-index", "baux/optcore", "baux/semantics"],
        "required_features": [],
    },
]

ARTIFACT_CRATES = ["charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "redb", "sha2"]

ARTIFACT_TEST_CRATES = ["charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "redb", "sha2", "tempfile"]

ARTIFACT_PROGRAMS = [
]

AUTOTUNE_CRATES = ["deser", "deser-json", "ndarray", "rayon", "sha2"]

AUTOTUNE_TEST_CRATES = ["deser", "deser-json", "ndarray", "rayon", "sha2", "tempfile"]

AUTOTUNE_PROGRAMS = [
]

BAYESOP_CRATES = []

BAYESOP_TEST_CRATES = []

BAYESOP_PROGRAMS = [
]

CLI_CRATES = ["clap", "deser", "libloading", "miniz_oxide", "ndarray", "rand", "sha2"]

CLI_TEST_CRATES = ["clap", "deser", "libloading", "miniz_oxide", "ndarray", "rand", "sha2"]

CLI_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "baux",
        "crate": "baux",
        "root": "src/bin/baux/main.rs",
        "crate_deps": ["clap", "deser", "libloading", "miniz_oxide", "ndarray", "rand", "sha2"],
        "local_deps": ["baux", "baux/engine", "tokamak", "tooling"],
        "required_features": [],
    },
]

CORPUS_CRATES = ["arrow-array", "deser", "futures", "opendal", "parquet", "parquet_opendal", "sha2", "tokenizers", "tokio"]

CORPUS_TEST_CRATES = ["arrow-array", "deser", "futures", "opendal", "parquet", "parquet_opendal", "sha2", "tokenizers", "tokio"]

CORPUS_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "baux-corpus",
        "crate": "baux_corpus",
        "root": "src/main.rs",
        "crate_deps": ["arrow-array", "deser", "futures", "opendal", "parquet", "parquet_opendal", "sha2", "tokenizers", "tokio"],
        "local_deps": ["baux"],
        "required_features": [],
    },
]

CUDA_CRATES = ["cuda-core", "cuda-host", "deser", "half", "memmap2", "rand", "rand_distr", "sha2"]

CUDA_TEST_CRATES = ["cuda-core", "cuda-host", "deser", "half", "memmap2", "rand", "rand_distr", "sha2"]

CUDA_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "baux-cuda",
        "crate": "baux_cuda",
        "root": "src/main.rs",
        "crate_deps": ["cuda-core", "cuda-host", "deser", "half", "memmap2", "rand", "rand_distr", "sha2"],
        "local_deps": ["baux", "baux/artifact", "baux/bayesop", "baux/ir/belief", "baux/ir/bo", "baux/ir/cpu", "baux/ir/executor", "baux/ir/krig", "baux/ir/ops", "baux/ir/plan", "baux/ir/schedule", "baux/ir/tileir", "baux/ir/tiles", "baux/ir/uop", "baux/semantics", "cuda"],
        "required_features": [],
    },
]

DEVICE_CRATES = ["cuda-core", "cuda-device", "cuda-host", "deser", "rand"]

DEVICE_TEST_CRATES = ["cuda-core", "cuda-device", "cuda-host", "deser", "rand"]

DEVICE_PROGRAMS = [
]

ENGINE_CRATES = ["ndarray", "rayon"]

ENGINE_TEST_CRATES = ["ndarray", "rayon"]

ENGINE_PROGRAMS = [
]

FBT_CRATES = ["deser", "rand", "rand_distr", "rayon", "sha2", "tokenizers"]

FBT_TEST_CRATES = ["deser", "rand", "rand_distr", "rayon", "sha2", "tempfile", "tokenizers"]

FBT_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "baux-serve",
        "crate": "baux_serve",
        "root": "src/bin/baux-serve/main.rs",
        "crate_deps": ["deser", "rand", "rand_distr", "rayon", "sha2", "tokenizers"],
        "local_deps": ["baux", "baux/ir/msl", "baux/ir/uop", "fbt", "fbt/fbtcore"],
        "required_features": [],
    },
]

IR_CRATES = []

IR_TEST_CRATES = []

IR_PROGRAMS = [
]

MODAL_RUNNER_CRATES = ["modal-rs", "tempfile", "tokio"]

MODAL_RUNNER_TEST_CRATES = ["modal-rs", "tempfile", "tokio"]

MODAL_RUNNER_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "baux-modal",
        "crate": "baux_modal",
        "root": "src/main.rs",
        "crate_deps": ["modal-rs", "tempfile", "tokio"],
        "local_deps": ["baux"],
        "required_features": [],
    },
]

NEIGHBOR_INDEX_CRATES = ["deser", "memmap2", "ndarray", "rand", "rayon", "thiserror"]

NEIGHBOR_INDEX_TEST_CRATES = ["deser", "memmap2", "ndarray", "rand", "rand_chacha", "rayon", "tempfile", "thiserror"]

NEIGHBOR_INDEX_PROGRAMS = [
]

PORTABLE_CRATES = ["deser", "deser-json"]

PORTABLE_TEST_CRATES = ["deser", "deser-json", "tempfile"]

PORTABLE_PROGRAMS = [
]

PROPERTIES_CRATES = ["hegeltest", "ndarray"]

PROPERTIES_TEST_CRATES = ["hegeltest", "ndarray"]

PROPERTIES_PROGRAMS = [
]

BAUX_PY_CRATES = ["ndarray", "numpy", "pyo3"]

BAUX_PY_TEST_CRATES = ["ndarray", "numpy", "pyo3"]

BAUX_PY_PROGRAMS = [
]

SEMANTICS_CRATES = ["deser", "deser-json", "rand", "sobol"]

SEMANTICS_TEST_CRATES = ["deser", "deser-json", "rand", "sobol"]

SEMANTICS_PROGRAMS = [
]

TOKAMAK_CRATES = ["candle-core", "candle-nn"]

TOKAMAK_TEST_CRATES = ["candle-core", "candle-nn"]

TOKAMAK_PROGRAMS = [
]

TOOLING_CRATES = ["clap", "deser", "rayon", "redb"]

TOOLING_TEST_CRATES = ["clap", "deser", "rayon", "redb"]

TOOLING_PROGRAMS = [
    {
        "version": "0.0.8",
        "name": "aircheck",
        "crate": "aircheck",
        "root": "src/bin/aircheck.rs",
        "crate_deps": ["clap", "deser", "rayon", "redb"],
        "local_deps": ["baux/artifact", "tooling"],
        "required_features": [],
    },
    {
        "version": "0.0.8",
        "name": "build-graph",
        "crate": "build_graph",
        "root": "src/bin/build-graph.rs",
        "crate_deps": ["clap", "deser", "rayon", "redb"],
        "local_deps": ["baux/artifact", "tooling"],
        "required_features": [],
    },
    {
        "version": "0.0.8",
        "name": "modgraph",
        "crate": "modgraph",
        "root": "src/bin/modgraph.rs",
        "crate_deps": ["clap", "deser", "rayon", "redb"],
        "local_deps": ["baux/artifact", "tooling"],
        "required_features": [],
    },
]

BELIEF_CRATES = []

BELIEF_TEST_CRATES = []

BELIEF_PROGRAMS = [
]

BO_CRATES = []

BO_TEST_CRATES = []

BO_PROGRAMS = [
]

BODENSE_CRATES = []

BODENSE_TEST_CRATES = []

BODENSE_PROGRAMS = [
]

BOEXEC_CRATES = []

BOEXEC_TEST_CRATES = []

BOEXEC_PROGRAMS = [
]

BOLOW_CRATES = []

BOLOW_TEST_CRATES = []

BOLOW_PROGRAMS = [
]

BOMHC_CRATES = []

BOMHC_TEST_CRATES = []

BOMHC_PROGRAMS = [
]

BOOPS_CRATES = []

BOOPS_TEST_CRATES = []

BOOPS_PROGRAMS = [
]

BOSTREAM_CRATES = []

BOSTREAM_TEST_CRATES = []

BOSTREAM_PROGRAMS = [
]

CPU_CRATES = []

CPU_TEST_CRATES = []

CPU_PROGRAMS = [
]

DECODE_CRATES = []

DECODE_TEST_CRATES = []

DECODE_PROGRAMS = [
]

EGRAPH_CRATES = []

EGRAPH_TEST_CRATES = []

EGRAPH_PROGRAMS = [
]

EXECUTOR_CRATES = []

EXECUTOR_TEST_CRATES = []

EXECUTOR_PROGRAMS = [
]

FBTCORE_CRATES = ["deser", "rand", "sha2", "tokenizers"]

FBTCORE_TEST_CRATES = ["deser", "rand", "sha2", "tempfile", "tokenizers"]

FBTCORE_PROGRAMS = [
]

FUSE_CRATES = []

FUSE_TEST_CRATES = []

FUSE_PROGRAMS = [
]

HARDCAML_CRATES = []

HARDCAML_TEST_CRATES = []

HARDCAML_PROGRAMS = [
]

HLO_CRATES = []

HLO_TEST_CRATES = []

HLO_PROGRAMS = [
]

IMPLPOOL_CRATES = []

IMPLPOOL_TEST_CRATES = []

IMPLPOOL_PROGRAMS = [
]

KRIG_CRATES = []

KRIG_TEST_CRATES = []

KRIG_PROGRAMS = [
]

LAYOUT_CRATES = []

LAYOUT_TEST_CRATES = []

LAYOUT_PROGRAMS = [
]

LEAF_CRATES = ["ndarray", "thiserror"]

LEAF_TEST_CRATES = ["ndarray", "thiserror"]

LEAF_PROGRAMS = [
]

METALOPT_CRATES = ["ndarray", "rayon"]

METALOPT_TEST_CRATES = ["ndarray", "rand", "rayon"]

METALOPT_PROGRAMS = [
]

MSL_CRATES = []

MSL_TEST_CRATES = []

MSL_PROGRAMS = [
]

OPS_CRATES = []

OPS_TEST_CRATES = []

OPS_PROGRAMS = [
]

OPTCORE_CRATES = ["deser", "ndarray", "rayon", "sha2", "thiserror"]

OPTCORE_TEST_CRATES = ["deser", "ndarray", "rayon", "sha2", "tempfile", "thiserror"]

OPTCORE_PROGRAMS = [
]

PLAN_CRATES = []

PLAN_TEST_CRATES = []

PLAN_PROGRAMS = [
]

SCHEDULE_CRATES = []

SCHEDULE_TEST_CRATES = []

SCHEDULE_PROGRAMS = [
]

SYNTH_CRATES = []

SYNTH_TEST_CRATES = []

SYNTH_PROGRAMS = [
]

TILEBC_CRATES = []

TILEBC_TEST_CRATES = []

TILEBC_PROGRAMS = [
]

TILEIR_CRATES = []

TILEIR_TEST_CRATES = []

TILEIR_PROGRAMS = [
]

TILES_CRATES = []

TILES_TEST_CRATES = []

TILES_PROGRAMS = [
]

TUNECORE_CRATES = ["deser", "deser-json", "ndarray", "sha2"]

TUNECORE_TEST_CRATES = ["deser", "deser-json", "ndarray", "sha2", "tempfile"]

TUNECORE_PROGRAMS = [
]

UOP_CRATES = []

UOP_TEST_CRATES = []

UOP_PROGRAMS = [
]

WIRE_CRATES = ["deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "sha2"]

WIRE_TEST_CRATES = ["deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "sha2", "tempfile"]

WIRE_PROGRAMS = [
]

RUST_EDITION = "2024"
