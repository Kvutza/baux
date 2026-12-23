load("@prelude//:native.bzl", "native")
load("@prelude//rust:cargo_package.bzl", "cargo")
load("@prelude//rust:cargo_buildscript.bzl", _buildscript_run = "buildscript_run")
load("//admin/buck2:python.bzl", "PYTHON_VERSION")

_PYO3_CONFIG = {
    "3.12": "696d706c656d656e746174696f6e3d43507974686f6e0a76657273696f6e3d332e31320a7368617265643d747275650a706f696e7465725f77696474683d36340a6275696c645f666c6167733d0a73757070726573735f6275696c645f7363726970745f6c696e6b5f6c696e65733d66616c73650a",
    "3.13": "696d706c656d656e746174696f6e3d43507974686f6e0a76657273696f6e3d332e31330a7368617265643d747275650a706f696e7465725f77696474683d36340a6275696c645f666c6167733d0a73757070726573735f6275696c645f7363726970745f6c696e6b5f6c696e65733d66616c73650a",
    "3.14": "696d706c656d656e746174696f6e3d43507974686f6e0a76657273696f6e3d332e31340a7368617265643d747275650a706f696e7465725f77696474683d36340a6275696c645f666c6167733d0a73757070726573735f6275696c645f7363726970745f6c696e6b5f6c696e65733d66616c73650a",
    "3.15": "696d706c656d656e746174696f6e3d43507974686f6e0a76657273696f6e3d332e31350a7368617265643d747275650a706f696e7465725f77696474683d36340a6275696c645f666c6167733d0a73757070726573735f6275696c645f7363726970745f6c696e6b5f6c696e65733d66616c73650a",
}

_PYO3_CONFIG_WASM32 = "696d706c656d656e746174696f6e3d43507974686f6e0a76657273696f6e3d332e31320a7368617265643d747275650a706f696e7465725f77696474683d33320a6275696c645f666c6167733d0a73757070726573735f6275696c645f7363726970745f6c696e6b5f6c696e65733d747275650a"

_DEV_INCREMENTAL = select({
    "root//:release-mode": False,
    "root//:wasm32-emscripten": False,
    "DEFAULT": True,
})

_DEV_LINK_FLAGS = select({
    "root//:release-mode": [],
    "root//:wasm32-emscripten": [],
    "root//:macos-arm64": ["-Clink-arg=-Wl,-no_deduplicate"],
    "DEFAULT": [],
})

_APP_LINT_FLAGS = [
    "-Ddead_code",
    "-Dunused_imports",
    "-Dunused_variables",
    "-Dunused_mut",
    "-Dunreachable_code",
]

_CUDA_ENABLED = read_config("baux", "cuda", "") == "1"

def app_rust_library(name, rustc_flags = None, **kwargs):
    flags = (rustc_flags or []) + _APP_LINT_FLAGS
    incremental_enabled = kwargs.pop("incremental_enabled", _DEV_INCREMENTAL)
    # Final cdylib links use LTO except CUDA builds whose device rlibs omit LLVM bitcode.
    if kwargs.get("dlopen_enable", False):
        if not _CUDA_ENABLED:
            flags = flags + select({
                "root//:release-mode": ["-Clto=thin"],
                "DEFAULT": [],
            })
        cargo.rust_library(
            name = name,
            incremental_enabled = incremental_enabled,
            rustc_flags = flags,
            **kwargs
        )
        return
    native.rust_library(
        name = name,
        incremental_enabled = incremental_enabled,
        rustc_flags = flags,
        **kwargs
    )

def app_rust_binary(name, rustc_flags = None, **kwargs):
    incremental_enabled = kwargs.pop("incremental_enabled", _DEV_INCREMENTAL)
    native.rust_binary(
        name = name,
        incremental_enabled = incremental_enabled,
        rustc_flags = (rustc_flags or []) + _DEV_LINK_FLAGS + _APP_LINT_FLAGS,
        **kwargs
    )

def app_rust_test(name, rustc_flags = None, **kwargs):
    incremental_enabled = kwargs.pop("incremental_enabled", _DEV_INCREMENTAL)
    link_style = kwargs.pop("link_style", "shared")
    rpath = kwargs.pop("rpath", True)
    runtime_dependency_handling = kwargs.pop("runtime_dependency_handling", "symlink")
    native.rust_test(
        name = name,
        incremental_enabled = incremental_enabled,
        link_style = link_style,
        rpath = rpath,
        runtime_dependency_handling = runtime_dependency_handling,
        rustc_flags = (rustc_flags or []) + _DEV_LINK_FLAGS,
        **kwargs
    )

def reindeer_rust_library(
        name,
        crate,
        rustc_flags = None,
        visibility = None,
        **kwargs):
    if crate == "cuda_bindings":
        srcs = list(kwargs.pop("srcs", [])) + native.glob(["fixups/cuda-bindings/cuda/fixtures/*.rs"])
        env = dict(kwargs.pop("env", {}))
        env["OUT_DIR"] = "../../../../../../../../rust/fixups/cuda-bindings/cuda/fixtures"
        env["CUTILE_RESOLVED_CUDA_TOOLKIT_PATH"] = "/usr/local/cuda"
        kwargs["srcs"] = srcs
        kwargs["env"] = env
    elif crate in ("candle_core", "candle_nn"):
        orig_features = list(kwargs.pop("features", []))
        non_metal_features = [f for f in orig_features if f != "metal"]
        kwargs["features"] = select({
            "root//:macos-arm64": orig_features,
            "DEFAULT": non_metal_features,
        })
        orig_deps = list(kwargs.pop("deps", []))
        metal_only_deps = (
            ":candle-metal-kernels-0.9",
            ":objc2-foundation-0.3",
            ":objc2-metal-0.3",
        )
        non_metal_deps = [d for d in orig_deps if d not in metal_only_deps]
        kwargs["deps"] = select({
            "root//:macos-arm64": orig_deps,
            "DEFAULT": non_metal_deps,
        })
    elif crate in ("adler2", "cuda_device", "deser", "miniz_oxide", "rand"):
        rustc_flags = (rustc_flags or []) + [
            "-Zalways-encode-mir",
            "-Csymbol-mangling-version=v0",
            "-Cdebug-assertions=off",
            "-Copt-level=3",
        ]
    cargo.rust_library(
        name = name,
        crate = crate,
        rustc_flags = rustc_flags or [],
        visibility = visibility,
        **kwargs
    )

def reindeer_rust_binary(name, rustc_flags = None, **kwargs):
    cargo.rust_binary(
        name = name,
        rustc_flags = rustc_flags or [],
        **kwargs
    )

def _pyo3_ffi_env(base_env, version):
    env = dict(base_env)
    env["PYO3_CROSS"] = "1"
    env["PYO3_CROSS_PYTHON_VERSION"] = version
    return env

def _pyo3_config_env(base_env, config):
    env = dict(base_env)
    env["DEP_PYTHON_PYO3_CONFIG"] = config
    return env

def buildscript_run(package_name, env = None, **kwargs):
    base_env = dict(env or {})
    if package_name == "pyo3-ffi":
        wasm_env = dict(base_env)
        wasm_env["PYO3_CROSS"] = "1"
        wasm_env["PYO3_CROSS_PYTHON_VERSION"] = "3.12"
        wasm_env["PYO3_CROSS_INCLUDE_DIR"] = "$(location toolchains//:pyodide-python-include)"
        wasm_env["PYO3_NO_PYTHON"] = "1"

        resolved_env = select({
            "root//:wasm32-emscripten": wasm_env,
            "root//:py312": _pyo3_ffi_env(base_env, "3.12"),
            "root//:py313": _pyo3_ffi_env(base_env, "3.13"),
            "root//:py314": _pyo3_ffi_env(base_env, "3.14"),
            "root//:py315": _pyo3_ffi_env(base_env, "3.15"),
            "DEFAULT": _pyo3_ffi_env(base_env, PYTHON_VERSION),
        })
    elif package_name in ["numpy", "pyo3"]:
        wasm_env = dict(base_env)
        wasm_env["DEP_PYTHON_PYO3_CONFIG"] = _PYO3_CONFIG_WASM32

        resolved_env = select({
            "root//:wasm32-emscripten": wasm_env,
            "root//:py312": _pyo3_config_env(base_env, _PYO3_CONFIG["3.12"]),
            "root//:py313": _pyo3_config_env(base_env, _PYO3_CONFIG["3.13"]),
            "root//:py314": _pyo3_config_env(base_env, _PYO3_CONFIG["3.14"]),
            "root//:py315": _pyo3_config_env(base_env, _PYO3_CONFIG["3.15"]),
            "DEFAULT": _pyo3_config_env(base_env, _PYO3_CONFIG[PYTHON_VERSION]),
        })
    else:
        resolved_env = base_env
    _buildscript_run(
        package_name = package_name,
        env = resolved_env,
        **kwargs
    )
