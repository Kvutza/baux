load(
    "//admin/buck2:python.bzl",
    "PYTHON_ABI",
    "PYTHON_REQUIRES",
    "PYTHON_VERSION",
    "PYTHON_VERSIONS",
    "python_abi_for",
    "python_extension_suffix",
    "python_extension_suffix_for",
)
load("//admin/buck2/cuda:defs.bzl", "cuda_oxide")
load("//admin/buck2/wheel:wheel.bzl", "python_site_tree", "python_wheel")
load("@toolchains//:wasm.bzl", "baux_py_wasm")

http_file(
    name = "click-wheel",
    urls = ["https://files.pythonhosted.org/packages/58/50/6c0d534c5f134586a8e1ba4e330569e32f057e33372ae556463212fb4cd3/click-8.5.0-py3-none-any.whl"],
    sha256 = "255bc9599cf7748b4b1a446ccc735421bd08a2ae529a8b88597d3de5664ee360",
    out = "click-8.5.0-py3-none-any.whl",
)

constraint_setting(name = "profile")

constraint_value(
    name = "release-mode",
    constraint_setting = ":profile",
    visibility = ["PUBLIC"],
)

constraint_setting(
    name = "python",
    visibility = ["PUBLIC"],
)

[
    constraint_value(
        name = "py" + v.replace(".", ""),
        constraint_setting = ":python",
        visibility = ["PUBLIC"],
    )
    for v in PYTHON_VERSIONS
]

platform(
    name = "macos-arm64-platform",
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
        ":py" + PYTHON_VERSION.replace(".", ""),
    ],
    visibility = ["PUBLIC"],
)

config_setting(
    name = "linux-arm64",
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:linux",
    ],
)

config_setting(
    name = "linux-x86_64",
    constraint_values = [
        "prelude//cpu/constraints:x86_64",
        "prelude//os/constraints:linux",
    ],
)

platform(
    name = "linux-arm64-platform",
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:linux",
        ":py" + PYTHON_VERSION.replace(".", ""),
    ],
    visibility = ["PUBLIC"],
)

platform(
    name = "linux-x86_64-platform",
    constraint_values = [
        "prelude//cpu/constraints:x86_64",
        "prelude//os/constraints:linux",
        ":py" + PYTHON_VERSION.replace(".", ""),
    ],
    visibility = ["PUBLIC"],
)

config_setting(
    name = "macos-arm64",
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
    ],
)

platform(
    name = "release-linux-arm64-platform",
    deps = [":linux-arm64-platform"],
    constraint_values = [":release-mode"],
)

platform(
    name = "release-linux-x86_64-platform",
    deps = [":linux-x86_64-platform"],
    constraint_values = [":release-mode"],
)

platform(
    name = "release-macos-arm64-platform",
    deps = [":macos-arm64-platform"],
    constraint_values = [":release-mode"],
)

config_setting(
    name = "wasm32-emscripten",
    constraint_values = [
        "prelude//cpu/constraints:cpu[wasm32]",
        "prelude//os/constraints:os[none]",
        "toolchains//:wasm32-emscripten",
    ],
    visibility = ["PUBLIC"],
)

platform(
    name = "wasm32-emscripten-platform",
    constraint_values = [
        "prelude//cpu/constraints:cpu[wasm32]",
        "prelude//os/constraints:os[none]",
        "toolchains//:wasm32-emscripten",
    ],
    visibility = ["PUBLIC"],
)

filegroup(
    name = "cargo-workspace",
    srcs = ["Cargo.toml"],
    visibility = ["PUBLIC"],
)

filegroup(
    name = "optimizer-python-source",
    srcs = glob([
        "python/baux/**/*.py",
        "tests/python_api/testsubmission.py",
        "tests/*fixtures*.py",
        "tests/fixtures/**/*.toml",
    ]),
    visibility = ["//admin/buck2/tests:optimizer-python"],
)

filegroup(
    name = "python-test-support",
    srcs = glob([
        "python/baux/**/*.py",
        "tests/*fixtures*.py",
        "tests/enn_helpers.py",
        "tests/morbo_objectives.py",
        "tests/fixtures/**/*.toml",
    ]),
    visibility = ["//admin/buck2/tests/..."],
)

filegroup(
    name = "lean-source",
    srcs = glob([
        "research/lean/BauxResearch/**/*.lean",
        "research/lean/lakefile.toml",
        "research/lean/lean-toolchain",
    ], exclude = ["research/lean/.lake/**"]),
    visibility = ["//admin/buck2/tests/..."],
)

filegroup(
    name = "extraction-source",
    srcs = glob(["research/extraction/*"]),
    visibility = ["//admin/buck2/tests/..."],
)

filegroup(
    name = "python-api-source",
    srcs = glob([
        "tests/python_api/*.py",
        "evals/python/*.py",
        "pyproject.toml",
    ]),
    visibility = ["//admin/buck2/tests:python-api"],
)

filegroup(
    name = "python-parity-source",
    srcs = glob([
        "tests/parity/**/*.py",
        "admin/ops/*.py",
    ]),
    visibility = ["//admin/buck2/tests:python-parity"],
)

filegroup(
    name = "python-interop-source",
    srcs = glob([
        "tests/interop/test_ax.py",
        "tests/interop/test_botorch.py",
        "tests/interop/test_dowker.py",
        "tests/interop/test_optuna.py",
        "tests/interop/test_trials.py",
        "evals/geometry/*.py",
    ]),
    visibility = ["//admin/buck2/tests:python-interop"],
)

filegroup(
    name = "resident-python-source",
    srcs = glob([
        "tests/interop/test_resident.py",
        "evals/torax/*.py",
        "evals/tokagym/*.py",
        "evals/python/*.py",
        "research/upstream/*.lock.toml",
    ]),
    visibility = [
        "//admin/buck2/tests:python-tokagym",
        "//admin/buck2/tests:python-torax",
        "//admin/buck2/tests:resident-python",
    ],
)

filegroup(
    name = "python-flame-source",
    srcs = glob([
        "tests/testflame*.py",
        "rust/crates/fbt/src/hnet/*.toml",
        "rust/crates/fbt/src/muon/*.toml",
    ]),
    visibility = ["//admin/buck2/tests:python-flame"],
)

filegroup(
    name = "python-qwen-source",
    srcs = glob([
        "tests/testqwen*.py",
        "tests/testgemma4tok.py",
    ]),
    visibility = ["//admin/buck2/tests:python-qwen"],
)

filegroup(
    name = "python-pretrain-source",
    srcs = glob([
        "tests/testpretrain*.py",
        "admin/ops/pretrain*.py",
    ]),
    visibility = ["//admin/buck2/tests:python-pretrain"],
)

filegroup(
    name = "python-ops-source",
    srcs = glob([
        "tests/testops*.py",
        "tests/opsstress*.py",
        "tests/testauditwhl.py",
        "tests/testbuildbootstrap.py",
        "tests/testcmpxvers.py",
        "tests/testcuda*.py",
        "tests/testrel*.py",
        "tests/testbenchdtsel.py",
        "tests/testcorpus.py",
        "tests/testagentcorpus.py",
        "admin/ops/*.py",
        "admin/tools/*",
        "admin/buck2/**/*.bzl",
        "Cargo.toml",
        "pyproject.toml",
    ]),
    visibility = ["//admin/buck2/tests:python-ops"],
)

filegroup(
    name = "python-core-source",
    srcs = glob(
        [
            "tests/test*.py",
            "performance/configs/*.toml",
            "rust/crates/baux/src/trust_region/*.toml",
        ],
        exclude = [
            "tests/test_pages.py",
            "tests/test_repl.py",
            "tests/testflame*.py",
            "tests/testqwen*.py",
            "tests/testgemma4tok.py",
            "tests/testpretrain*.py",
            "tests/testops*.py",
            "tests/testauditwhl.py",
            "tests/testbuildbootstrap.py",
            "tests/testcmpxvers.py",
            "tests/testcuda*.py",
            "tests/testrel*.py",
            "tests/testbenchdtsel.py",
            "tests/testcorpus*.py",
            "tests/testagentcorpus.py",
        ],
    ),
    visibility = ["//admin/buck2/tests:python-core"],
)

filegroup(
    name = "compiler-source",
    srcs = glob(["python/baux/**/*.py", "tests/compiler/*.py"]),
    visibility = ["//admin/buck2/tests/..."],
)

filegroup(
    name = "cuda-package",
    srcs = {
        path: path
        for path in glob(["python/baux/**/*.py"]) + [
            "LICENSE",
            "NOTICE",
            "README.md",
            "rust-toolchain.toml",
        ]
    } | {
        "admin/ops/cuda_wheel.py": "//admin:ops/cuda_wheel.py",
    },
    visibility = ["PUBLIC"],
)

cuda_oxide(
    name = "cuda",
    package = ":cuda-package",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    spine = "//rust/crates/cuda:baux-cuda-bin",
    runner = "//rust/crates/cli:baux",
    corpus = "//rust/crates/corpus:corpus",
    sources = {
        "baux": "//rust/crates/baux:baux-source",
        "baux_artifact": "//rust/crates/baux/artifact:source",
        "baux_autotune": "//rust/crates/baux/autotune:source",
        "baux_bayesop": "//rust/crates/baux/bayesop:source",
        "baux_engine": "//rust/crates/baux/engine:source",
        "baux_ir": "//rust/crates/baux/ir:source",
        "baux_neighbor_index": "//rust/crates/baux/neighbor-index:source",
        "baux_portable": "//rust/crates/baux/portable:source",
        "baux_resident": "//rust/crates/baux/resident:source",
        "baux_semantics": "//rust/crates/baux/semantics:source",
        "baux_py": "//rust/crates/baux-py:python-source",
        "cli": "//rust/crates/cli:source",
        "corpus": "//rust/crates/corpus:source",
        "cuda": "//rust/crates/cuda:source",
        "fbt": "//rust/crates/fbt:source",
        "modal-runner": "//rust/crates/modal-runner:modal-source",
        "properties": "//rust/crates/properties:source",
        "tokamak": "//rust/crates/tokamak:source",
        "tooling": "//rust/crates/tooling:source",
    },
    parity = "//admin:ops/bf16_parity.py",
    click = ":click-wheel",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
)

python_wheel(
    name = "wheel-linux-arm64",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("linux-aarch64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "manylinux_2_28_aarch64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py"]),
    readme = "README.md",
    runtime_libraries = [],
    target_compatible_with = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:linux",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

python_wheel(
    name = "wheel-linux-x86_64",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("linux-x86_64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "manylinux_2_28_x86_64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py"]),
    readme = "README.md",
    runtime_libraries = [],
    target_compatible_with = [
        "prelude//cpu/constraints:x86_64",
        "prelude//os/constraints:linux",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

python_wheel(
    name = "wheel-macos-arm64",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("macos-arm64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "macosx_11_0_arm64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py"]),
    readme = "README.md",
    runtime_libraries = [],
    target_compatible_with = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

python_wheel(
    name = "wheel-compiler-macos-arm64",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("macos-arm64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "macosx_13_0_arm64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py"]),
    readme = "README.md",
    runtime_libraries = [
        "//admin/buck2/native:openmp-build[lib]",
        "//admin/buck2/iree:build[library]",
        "//admin/buck2/iree:compiler-library",
        "//admin/buck2/tvm:build[bridge]",
        "//admin/buck2/tvm:build[license]",
        "//admin/buck2/tvm:build[ffi-license]",
        "//admin/buck2/tvm:build[notice]",
        "//admin/buck2/tvm:ffi-library",
        "//admin/buck2/tvm:runtime-library",
        "//admin/buck2/tvm:compiler-library",
        "//admin/buck2/tvm:metal-library",
        "//rust/crates/baux:hlo-import",
        "//admin/buck2/pjrt:bridge",
        "//admin/buck2/pjrt:build[library]",
        "//admin/buck2/pjrt:build[license]",
    ],
    target_compatible_with = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

configured_alias(
    name = "wheel-linux-arm64-release",
    actual = ":wheel-linux-arm64",
    platform = ":release-linux-arm64-platform",
)

configured_alias(
    name = "wheel-linux-x86_64-release",
    actual = ":wheel-linux-x86_64",
    platform = ":release-linux-x86_64-platform",
)

configured_alias(
    name = "wheel-macos-arm64-release",
    actual = ":wheel-macos-arm64",
    platform = ":release-macos-arm64-platform",
)

python_site_tree(
    name = "python-site",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = select({
        ":linux-arm64": python_extension_suffix("linux-aarch64"),
        ":linux-x86_64": python_extension_suffix("linux-x86_64"),
        ":macos-arm64": python_extension_suffix("macos-arm64"),
    }),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    package = "baux",
    python_srcs = glob(["python/baux/**/*.py"]),
    visibility = ["PUBLIC"],
)

alias(
    name = "wheel-dev",
    actual = select({
        ":linux-arm64": ":wheel-linux-arm64",
        ":linux-x86_64": ":wheel-linux-x86_64",
        ":macos-arm64": ":wheel-macos-arm64",
    }),
    visibility = ["PUBLIC"],
)

alias(
    name = "wheel",
    actual = select({
        ":linux-arm64": ":wheel-linux-arm64-release",
        ":linux-x86_64": ":wheel-linux-x86_64-release",
        ":macos-arm64": ":wheel-macos-arm64-release",
    }),
    visibility = ["PUBLIC"],
)

[
    (
        platform(
            name = "release-" + plat_name + "-py" + v.replace(".", "") + "-platform",
            constraint_values = [
                cpu_c,
                os_c,
                ":release-mode",
                ":py" + v.replace(".", ""),
            ],
            visibility = ["PUBLIC"],
        ),
        python_wheel(
            name = "wheel-" + plat_name + "-" + python_abi_for(v),
            extension = "//rust/crates/baux-py:baux-py[shared]",
            extension_suffix = python_extension_suffix_for(plat_name, v),
            fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
            license = "LICENSE",
            notice = "NOTICE",
            package = "baux",
            platform_tag = plat_tag,
            python_abi = python_abi_for(v),
            python_requires = PYTHON_REQUIRES,
            python_srcs = glob(["python/baux/**/*.py"]),
            readme = "README.md",
            runtime_libraries = rt_libs,
            target_compatible_with = [cpu_c, os_c],
            version = read_config("baux", "release_version", "0.0.8"),
        ),
        configured_alias(
            name = "wheel-" + plat_name + "-" + python_abi_for(v) + "-release",
            actual = ":wheel-" + plat_name + "-" + python_abi_for(v),
            platform = ":release-" + plat_name + "-py" + v.replace(".", "") + "-platform",
        ),
    )
    for plat_name, plat_tag, cpu_c, os_c, rt_libs in [
        (
            "macos-arm64",
            "macosx_11_0_arm64",
            "prelude//cpu/constraints:arm64",
            "prelude//os/constraints:macos",
            [],
        ),
        (
            "linux-arm64",
            "manylinux_2_28_aarch64",
            "prelude//cpu/constraints:arm64",
            "prelude//os/constraints:linux",
            [],
        ),
        (
            "linux-x86_64",
            "manylinux_2_28_x86_64",
            "prelude//cpu/constraints:x86_64",
            "prelude//os/constraints:linux",
            [],
        ),
    ]
    for v in PYTHON_VERSIONS
]

[
    alias(
        name = "wheel-py" + v.replace(".", ""),
        actual = select({
            ":linux-arm64": ":wheel-linux-arm64-" + python_abi_for(v) + "-release",
            ":linux-x86_64": ":wheel-linux-x86_64-" + python_abi_for(v) + "-release",
            ":macos-arm64": ":wheel-macos-arm64-" + python_abi_for(v) + "-release",
        }),
        visibility = ["PUBLIC"],
    )
    for v in PYTHON_VERSIONS
]

filegroup(
    name = "wheels",
    srcs = [":wheel-py" + v.replace(".", "") for v in PYTHON_VERSIONS],
    visibility = ["PUBLIC"],
)

baux_py_wasm(
    name = "baux-py-wasm",
    src = "//rust/crates/baux-py:baux-py[shared]",
    out = "baux_rust.cpython-312-wasm32-emscripten.so",
    visibility = ["PUBLIC"],
)
