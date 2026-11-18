"""Generated from Cargo metadata by admin/tools/build-parity --sync. Do not edit."""

BAUX_CRATES = ["anstream", "anstyle", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "rand", "rand_distr", "rayon", "redb", "sha2", "sobol", "thiserror"]

BAUX_TEST_CRATES = ["anstream", "anstyle", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rand_distr", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"]

BAUX_PROGRAMS = [
    {
        "version": "0.0.7",
        "name": "baux-tune",
        "crate": "baux_tune",
        "root": "src/bin/baux-tune/main.rs",
        "crate_deps": ["anstream", "anstyle", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "rand", "rand_distr", "rayon", "redb", "sha2", "sobol", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/neighbor-index", "baux/semantics"],
        "required_features": [],
    },
    {
        "version": "0.0.7",
        "name": "enn_posterior",
        "crate": "enn_posterior",
        "root": "examples/enn_posterior.rs",
        "crate_deps": ["anstream", "anstyle", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rand_distr", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/neighbor-index", "baux/semantics"],
        "required_features": [],
    },
    {
        "version": "0.0.7",
        "name": "knn_bench",
        "crate": "knn_bench",
        "root": "examples/knn_bench.rs",
        "crate_deps": ["anstream", "anstyle", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rand_distr", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/neighbor-index", "baux/semantics"],
        "required_features": ["metal"],
    },
    {
        "version": "0.0.7",
        "name": "posterior_bench",
        "crate": "posterior_bench",
        "root": "examples/posterior_bench.rs",
        "crate_deps": ["anstream", "anstyle", "charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "memmap2", "ndarray", "numpy", "rand", "rand_chacha", "rand_distr", "rayon", "redb", "sha2", "sobol", "tempfile", "thiserror"],
        "local_deps": ["baux", "baux/artifact", "baux/neighbor-index", "baux/semantics"],
        "required_features": [],
    },
]

ARTIFACT_CRATES = ["charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "redb", "sha2"]

ARTIFACT_TEST_CRATES = ["charming", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "jiff", "kuva", "redb", "sha2", "tempfile"]

ARTIFACT_PROGRAMS = [
]

CLI_CRATES = ["clap", "deser", "miniz_oxide", "ndarray", "rand", "sha2"]

CLI_TEST_CRATES = ["clap", "deser", "miniz_oxide", "ndarray", "rand", "sha2"]

CLI_PROGRAMS = [
    {
        "version": "0.0.7",
        "name": "baux",
        "crate": "baux",
        "root": "src/bin/baux/main.rs",
        "crate_deps": ["clap", "deser", "miniz_oxide", "ndarray", "rand", "sha2"],
        "local_deps": ["baux", "tokamak", "tooling"],
        "required_features": [],
    },
]

CORPUS_CRATES = ["arrow-array", "deser", "futures", "opendal", "parquet", "parquet_opendal", "sha2", "tokenizers", "tokio"]

CORPUS_TEST_CRATES = ["arrow-array", "deser", "futures", "opendal", "parquet", "parquet_opendal", "sha2", "tokenizers", "tokio"]

CORPUS_PROGRAMS = [
    {
        "version": "0.0.7",
        "name": "baux-corpus",
        "crate": "baux_corpus",
        "root": "src/main.rs",
        "crate_deps": ["arrow-array", "deser", "futures", "opendal", "parquet", "parquet_opendal", "sha2", "tokenizers", "tokio"],
        "local_deps": ["baux"],
        "required_features": [],
    },
]

CUDA_CRATES = ["anstream", "anstyle", "charming", "cuda-core", "cuda-host", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "half", "jiff", "kuva", "memmap2", "rand", "rand_distr", "redb", "sha2"]

CUDA_TEST_CRATES = ["anstream", "anstyle", "charming", "cuda-core", "cuda-host", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "half", "jiff", "kuva", "memmap2", "rand", "rand_distr", "redb", "sha2"]

CUDA_PROGRAMS = [
    {
        "version": "0.0.7",
        "name": "baux-cuda",
        "crate": "baux_cuda",
        "root": "src/main.rs",
        "crate_deps": ["anstream", "anstyle", "charming", "cuda-core", "cuda-host", "deser", "deser-cbor", "deser-json", "deser-toml", "deser-value", "half", "jiff", "kuva", "memmap2", "rand", "rand_distr", "redb", "sha2"],
        "local_deps": ["baux", "cuda", "cuda/device"],
        "required_features": [],
    },
]

DEVICE_CRATES = ["cuda-core", "cuda-device", "cuda-host", "deser", "rand"]

DEVICE_TEST_CRATES = ["cuda-core", "cuda-device", "cuda-host", "deser", "rand"]

DEVICE_PROGRAMS = [
]

FBT_CRATES = ["deser", "memmap2", "ndarray", "rand", "rand_distr", "rayon", "sha2", "tokenizers"]

FBT_TEST_CRATES = ["deser", "memmap2", "ndarray", "rand", "rand_chacha", "rand_distr", "rayon", "sha2", "tempfile", "tokenizers"]

FBT_PROGRAMS = [
    {
        "version": "0.0.7",
        "name": "baux-serve",
        "crate": "baux_serve",
        "root": "src/bin/baux-serve/main.rs",
        "crate_deps": ["deser", "memmap2", "ndarray", "rand", "rand_distr", "rayon", "sha2", "tokenizers"],
        "local_deps": ["baux", "fbt"],
        "required_features": [],
    },
    {
        "version": "0.0.7",
        "name": "baux-tune-worker",
        "crate": "baux_tune_worker",
        "root": "src/bin/baux-tune-worker/main.rs",
        "crate_deps": ["deser", "memmap2", "ndarray", "rand", "rand_distr", "rayon", "sha2", "tokenizers"],
        "local_deps": ["baux", "fbt"],
        "required_features": [],
    },
]

MODAL_RUNNER_CRATES = ["modal-rs", "tempfile", "tokio"]

MODAL_RUNNER_TEST_CRATES = ["modal-rs", "tempfile", "tokio"]

MODAL_RUNNER_PROGRAMS = [
    {
        "version": "0.0.7",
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

PROPERTIES_CRATES = ["hegeltest", "ndarray", "rand"]

PROPERTIES_TEST_CRATES = ["hegeltest", "ndarray", "rand"]

PROPERTIES_PROGRAMS = [
]

BAUX_PY_CRATES = ["ndarray", "numpy", "pyo3", "rand"]

BAUX_PY_TEST_CRATES = ["ndarray", "numpy", "pyo3", "rand"]

BAUX_PY_PROGRAMS = [
]

SEMANTICS_CRATES = ["deser", "deser-json", "rand", "sha2", "sobol"]

SEMANTICS_TEST_CRATES = ["deser", "deser-json", "rand", "sha2", "sobol"]

SEMANTICS_PROGRAMS = [
]

TOKAMAK_CRATES = ["candle-core", "candle-nn", "deser", "ndarray", "rand", "rand_distr"]

TOKAMAK_TEST_CRATES = ["candle-core", "candle-nn", "deser", "ndarray", "rand", "rand_distr"]

TOKAMAK_PROGRAMS = [
]

TOOLING_CRATES = ["clap", "deser"]

TOOLING_TEST_CRATES = ["clap", "deser"]

TOOLING_PROGRAMS = [
    {
        "version": "0.0.7",
        "name": "build-graph",
        "crate": "build_graph",
        "root": "src/bin/build-graph.rs",
        "crate_deps": ["clap", "deser"],
        "local_deps": ["baux/artifact", "tooling"],
        "required_features": [],
    },
]

RUST_EDITION = "2024"
