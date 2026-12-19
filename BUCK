load("@toolchains//:wasm.bzl", "baux_py_wasm")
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

http_file(
    name = "click-wheel",
    out = "click-8.5.0-py3-none-any.whl",
    sha256 = "255bc9599cf7748b4b1a446ccc735421bd08a2ae529a8b88597d3de5664ee360",
    urls = ["https://files.pythonhosted.org/packages/58/50/6c0d534c5f134586a8e1ba4e330569e32f057e33372ae556463212fb4cd3/click-8.5.0-py3-none-any.whl"],
)

constraint_setting(name = "profile")

constraint_value(
    constraint_setting = ":profile",
    name = "release-mode",
    visibility = ["PUBLIC"],
)

constraint_setting(
    name = "python",
    visibility = ["PUBLIC"],
)

[
    constraint_value(
        constraint_setting = ":python",
        name = "py" + v.replace(".", ""),
        visibility = ["PUBLIC"],
    )
    for v in PYTHON_VERSIONS
]

platform(
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
        ":py" + PYTHON_VERSION.replace(".", ""),
    ],
    name = "macos-arm64-platform",
    visibility = ["PUBLIC"],
)

config_setting(
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:linux",
    ],
    name = "linux-arm64",
)

config_setting(
    constraint_values = [
        "prelude//cpu/constraints:x86_64",
        "prelude//os/constraints:linux",
    ],
    name = "linux-x86_64",
)

platform(
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:linux",
        ":py" + PYTHON_VERSION.replace(".", ""),
    ],
    name = "linux-arm64-platform",
    visibility = ["PUBLIC"],
)

platform(
    constraint_values = [
        "prelude//cpu/constraints:x86_64",
        "prelude//os/constraints:linux",
        ":py" + PYTHON_VERSION.replace(".", ""),
    ],
    name = "linux-x86_64-platform",
    visibility = ["PUBLIC"],
)

config_setting(
    constraint_values = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
    ],
    name = "macos-arm64",
)

platform(
    constraint_values = [":release-mode"],
    deps = [":linux-arm64-platform"],
    name = "release-linux-arm64-platform",
)

platform(
    constraint_values = [":release-mode"],
    deps = [":linux-x86_64-platform"],
    name = "release-linux-x86_64-platform",
)

platform(
    constraint_values = [":release-mode"],
    deps = [":macos-arm64-platform"],
    name = "release-macos-arm64-platform",
)

config_setting(
    constraint_values = [
        "prelude//cpu/constraints:cpu[wasm32]",
        "prelude//os/constraints:os[none]",
        "toolchains//:wasm32-emscripten",
    ],
    name = "wasm32-emscripten",
    visibility = ["PUBLIC"],
)

platform(
    constraint_values = [
        "prelude//cpu/constraints:cpu[wasm32]",
        "prelude//os/constraints:os[none]",
        "toolchains//:wasm32-emscripten",
    ],
    name = "wasm32-emscripten-platform",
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
    srcs = glob(
        [
            "research/lean/BauxResearch/**/*.lean",
            "research/lean/lakefile.toml",
            "research/lean/lean-toolchain",
        ],
        exclude = ["research/lean/.lake/**"],
    ),
    visibility = ["//admin/buck2/tests/..."],
)

filegroup(
    name = "extraction-source",
    srcs = glob(["research/extraction/*"]),
    visibility = ["//admin/buck2/tests/..."],
)

filegroup(
    name = "python-api-core-source",
    srcs = glob(
        [
            "tests/python_api/*.py",
            "evals/python/*.py",
            "pyproject.toml",
        ],
        exclude = [
            "tests/python_api/test_fbt.py",
            "tests/python_api/test_fbtckpt.py",
            "tests/python_api/test_fbtknobs.py",
            "tests/python_api/test_expboep.py",
            "tests/python_api/test_optaxapi.py",
            "tests/python_api/test_profile.py",
            "tests/python_api/test_funcmetal.py",
            "tests/python_api/testmetalopt.py",
        ],
    ),
    visibility = [
        "//admin/buck2/tests:python-api",
        "//admin/buck2/tests:python-api-core",
    ],
)

filegroup(
    name = "python-api-fbt-source",
    srcs = [
        "tests/python_api/fbtcases.py",
        "tests/python_api/test_expboep.py",
        "tests/python_api/test_fbt.py",
        "tests/python_api/test_fbtckpt.py",
        "tests/python_api/test_fbtknobs.py",
        "tests/python_api/test_optaxapi.py",
        "tests/python_api/test_profile.py",
    ],
    visibility = [
        "//admin/buck2/tests:python-api",
        "//admin/buck2/tests:python-api-fbt",
    ],
)

filegroup(
    name = "python-api-metal-source",
    srcs = [
        "tests/python_api/test_funcmetal.py",
        "tests/python_api/testmetalopt.py",
    ],
    visibility = [
        "//admin/buck2/tests:python-api",
        "//admin/buck2/tests:python-api-metal",
    ],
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
    name = "python-pretrain-source",
    srcs = glob([
        "tests/testpretrain*.py",
        "tests/testgemma4tok.py",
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
            "rust/crates/baux/optcore/src/trust_region/*.toml",
        ],
        exclude = [
            "tests/test_pages.py",
            "tests/test_repl.py",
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
        for path in glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"])
        + [
            "LICENSE",
            "NOTICE",
            "README.md",
            "rust-toolchain.toml",
        ]
    }
    | {
        "admin/ops/cuda_wheel.py": "//admin:ops/cuda_wheel.py",
    },
    visibility = ["PUBLIC"],
)

cuda_oxide(
    click = ":click-wheel",
    corpus = "//rust/crates/corpus:corpus",
    extension = "//rust/crates/baux-py:baux-py[shared]",
    name = "cuda",
    package = ":cuda-package",
    parity = "//admin:ops/bf16_parity.py",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    runner = "//rust/crates/cli:baux",
    sources = {
        "baux": "//rust/crates/baux:baux-source",
        "artcore": "//rust/crates/baux/artifact/artcore:source",
        "baux_artifact": "//rust/crates/baux/artifact:source",
        "baux_autotune": "//rust/crates/baux/autotune:source",
        "tunecore": "//rust/crates/baux/autotune/tunecore:source",
        "baux_bayesop": "//rust/crates/baux/bayesop:source",
        "bodense": "//rust/crates/baux/bayesop/bodense:source",
        "boexec": "//rust/crates/baux/bayesop/boexec:source",
        "bolow": "//rust/crates/baux/bayesop/bolow:source",
        "bomhc": "//rust/crates/baux/bayesop/bomhc:source",
        "boops": "//rust/crates/baux/bayesop/boops:source",
        "bostream": "//rust/crates/baux/bayesop/bostream:source",
        "wire": "//rust/crates/baux/artifact/wire:source",
        "baux_engine": "//rust/crates/baux/engine:source",
        "baux_ir": "//rust/crates/baux/ir:source",
        "baux_neighbor_index": "//rust/crates/baux/neighbor-index:source",
        "baux_portable": "//rust/crates/baux/portable:source",
        "baux_py": "//rust/crates/baux-py:python-source",
        "metalopt": "//rust/crates/baux/metalopt:source",
        "baux_semantics": "//rust/crates/baux/semantics:source",
        "cli": "//rust/crates/cli:source",
        "corpus": "//rust/crates/corpus:source",
        "cuda": "//rust/crates/cuda:source",
        "fbt": "//rust/crates/fbt:source",
        "fbtcore": "//rust/crates/fbt/fbtcore:source",
        "ir_belief": "//rust/crates/baux/ir/belief:source",
        "ir_bo": "//rust/crates/baux/ir/bo:source",
        "ir_cpu": "//rust/crates/baux/ir/cpu:source",
        "ir_decode": "//rust/crates/baux/ir/decode:source",
        "ir_egraph": "//rust/crates/baux/ir/egraph:source",
        "ir_executor": "//rust/crates/baux/ir/executor:source",
        "ir_fuse": "//rust/crates/baux/ir/fuse:source",
        "ir_hardcaml": "//rust/crates/baux/ir/hardcaml:source",
        "ir_hlo": "//rust/crates/baux/ir/hlo:source",
        "ir_implpool": "//rust/crates/baux/ir/implpool:source",
        "ir_krig": "//rust/crates/baux/ir/krig:source",
        "ir_layout": "//rust/crates/baux/ir/layout:source",
        "ir_msl": "//rust/crates/baux/ir/msl:source",
        "ir_ops": "//rust/crates/baux/ir/ops:source",
        "ir_plan": "//rust/crates/baux/ir/plan:source",
        "ir_schedule": "//rust/crates/baux/ir/schedule:source",
        "ir_synth": "//rust/crates/baux/ir/synth:source",
        "ir_tilebc": "//rust/crates/baux/ir/tilebc:source",
        "ir_tileir": "//rust/crates/baux/ir/tileir:source",
        "ir_tiles": "//rust/crates/baux/ir/tiles:source",
        "ir_uop": "//rust/crates/baux/ir/uop:source",
        "leaf": "//rust/crates/baux/leaf:source",
        "optcore": "//rust/crates/baux/optcore:source",
        "modal-runner": "//rust/crates/modal-runner:modal-source",
        "properties": "//rust/crates/properties:source",
        "tokamak": "//rust/crates/tokamak:source",
        "tooling": "//rust/crates/tooling:source",
    },
    spine = "//rust/crates/cuda:baux-cuda-bin",
)

python_wheel(
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("linux-aarch64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    name = "wheel-linux-arm64",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "manylinux_2_28_aarch64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"]),
    readme = "README.md",
    runtime_libraries = [],
    target_compatible_with = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:linux",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

python_wheel(
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("linux-x86_64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    name = "wheel-linux-x86_64",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "manylinux_2_28_x86_64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"]),
    readme = "README.md",
    runtime_libraries = [],
    target_compatible_with = [
        "prelude//cpu/constraints:x86_64",
        "prelude//os/constraints:linux",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

python_wheel(
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("macos-arm64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    name = "wheel-macos-arm64",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "macosx_11_0_arm64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"]),
    readme = "README.md",
    runtime_libraries = [],
    target_compatible_with = [
        "prelude//cpu/constraints:arm64",
        "prelude//os/constraints:macos",
    ],
    version = read_config("baux", "release_version", "0.0.8"),
)

python_wheel(
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = python_extension_suffix("macos-arm64"),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    license = "LICENSE",
    name = "wheel-compiler-macos-arm64",
    notice = "NOTICE",
    package = "baux",
    platform_tag = "macosx_13_0_arm64",
    python_abi = PYTHON_ABI,
    python_requires = PYTHON_REQUIRES,
    python_srcs = glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"]),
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
    actual = ":wheel-linux-arm64",
    name = "wheel-linux-arm64-release",
    platform = ":release-linux-arm64-platform",
)

configured_alias(
    actual = ":wheel-linux-x86_64",
    name = "wheel-linux-x86_64-release",
    platform = ":release-linux-x86_64-platform",
)

configured_alias(
    actual = ":wheel-macos-arm64",
    name = "wheel-macos-arm64-release",
    platform = ":release-macos-arm64-platform",
)

python_site_tree(
    extension = "//rust/crates/baux-py:baux-py[shared]",
    extension_suffix = select({
        ":linux-arm64": python_extension_suffix("linux-aarch64"),
        ":linux-x86_64": python_extension_suffix("linux-x86_64"),
        ":macos-arm64": python_extension_suffix("macos-arm64"),
    }),
    fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
    name = "python-site",
    package = "baux",
    python_srcs = glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"]),
    visibility = ["PUBLIC"],
)

alias(
    actual = select({
        ":linux-arm64": ":wheel-linux-arm64",
        ":linux-x86_64": ":wheel-linux-x86_64",
        ":macos-arm64": ":wheel-macos-arm64",
    }),
    name = "wheel-dev",
    visibility = ["PUBLIC"],
)

alias(
    actual = select({
        ":linux-arm64": ":wheel-linux-arm64-release",
        ":linux-x86_64": ":wheel-linux-x86_64-release",
        ":macos-arm64": ":wheel-macos-arm64-release",
    }),
    name = "wheel",
    visibility = ["PUBLIC"],
)

[
    (
        platform(
            constraint_values = [
                cpu_c,
                os_c,
                ":release-mode",
                ":py" + v.replace(".", ""),
            ],
            name = "release-" + plat_name + "-py" + v.replace(".", "") + "-platform",
            visibility = ["PUBLIC"],
        ),
        python_wheel(
            extension = "//rust/crates/baux-py:baux-py[shared]",
            extension_suffix = python_extension_suffix_for(plat_name, v),
            fixture_srcs = glob(["tests/fixtures/optimizer/*.toml", "tests/fixtures/morbo/*.toml"]),
            license = "LICENSE",
            name = "wheel-" + plat_name + "-" + python_abi_for(v),
            notice = "NOTICE",
            package = "baux",
            platform_tag = plat_tag,
            python_abi = python_abi_for(v),
            python_requires = PYTHON_REQUIRES,
            python_srcs = glob(["python/baux/**/*.py", "python/baux/**/*.pyi", "python/baux/py.typed"]),
            readme = "README.md",
            runtime_libraries = rt_libs,
            target_compatible_with = [cpu_c, os_c],
            version = read_config("baux", "release_version", "0.0.8"),
        ),
        configured_alias(
            actual = ":wheel-" + plat_name + "-" + python_abi_for(v),
            name = "wheel-" + plat_name + "-" + python_abi_for(v) + "-release",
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
        actual = select({
            ":linux-arm64": ":wheel-linux-arm64-" + python_abi_for(v) + "-release",
            ":linux-x86_64": ":wheel-linux-x86_64-" + python_abi_for(v) + "-release",
            ":macos-arm64": ":wheel-macos-arm64-" + python_abi_for(v) + "-release",
        }),
        name = "wheel-py" + v.replace(".", ""),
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
    out = "bx.cpython-312-wasm32-emscripten.so",
    src = "//rust/crates/baux-py:baux-py[shared]",
    visibility = ["PUBLIC"],
)
