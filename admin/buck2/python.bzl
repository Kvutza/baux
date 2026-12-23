PYTHON_VERSION = read_config("baux", "python_version", "3.14")
PYTHON_VERSIONS = ("3.12", "3.13", "3.14", "3.15")

_PYTHON_CONFIGS = {
    "3.12": struct(
        abi = "cp312",
        compiler_environment = "compiler-py312",
        environment = "baux-py312",
        extension_infix = "312",
    ),
    "3.13": struct(
        abi = "cp313",
        compiler_environment = "compiler-py313",
        environment = "baux-py313",
        extension_infix = "313",
    ),
    "3.14": struct(
        abi = "cp314",
        compiler_environment = "compiler-py314",
        environment = "baux-py314",
        extension_infix = "314",
    ),
    "3.15": struct(
        abi = "cp315",
        compiler_environment = "compiler-py315",
        environment = "baux-py315",
        extension_infix = "315",
    ),
}
if PYTHON_VERSION not in _PYTHON_CONFIGS:
    fail("baux.python_version must be 3.12 through 3.15, got {}".format(PYTHON_VERSION))

_PYTHON = _PYTHON_CONFIGS[PYTHON_VERSION]

PYTHON_ABI = _PYTHON.abi
PYTHON_COMPILER_ENVIRONMENT = _PYTHON.compiler_environment
PYTHON_ENVIRONMENT = _PYTHON.environment
PYTHON_REQUIRES = ">=3.12,<3.16"

def python_abi_for(version):
    if version not in _PYTHON_CONFIGS:
        fail("unsupported Python version: {}".format(version))
    return _PYTHON_CONFIGS[version].abi

def python_constraint_for(version):
    return "root//:py" + version.replace(".", "")

def python_extension_suffix_for(platform, version):
    if version not in _PYTHON_CONFIGS:
        fail("unsupported Python version: {}".format(version))
    cfg = _PYTHON_CONFIGS[version]
    if platform in ("linux-aarch64", "linux-arm64"):
        return ".cpython-{}-aarch64-linux-gnu.so".format(cfg.extension_infix)
    if platform == "linux-x86_64":
        return ".cpython-{}-x86_64-linux-gnu.so".format(cfg.extension_infix)
    if platform == "macos-arm64":
        return ".cpython-{}-darwin.so".format(cfg.extension_infix)
    fail("unsupported Python extension platform: {}".format(platform))

def python_extension_suffix(platform):
    return python_extension_suffix_for(platform, PYTHON_VERSION)

def test_python():
    """Hermetic test interpreter for the configured ABI (see pythondeps)."""
    short = PYTHON_VERSION.replace(".", "")
    return select({
        "//:linux-arm64": "$(location //admin/buck2/pythondeps:testenv-py" + short + "-linux-aarch64)/bin/python" + PYTHON_VERSION,
        "//:linux-x86_64": "$(location //admin/buck2/pythondeps:testenv-py" + short + "-linux-x86_64)/bin/python" + PYTHON_VERSION,
        "//:macos-arm64": "$(location //admin/buck2/pythondeps:testenv-py" + short + "-osx-arm64)/bin/python" + PYTHON_VERSION,
    })

def pick_wheel(by_abi):
    arms = {
        "//:py" + abi.replace(".", ""): select(plats)
        for abi, plats in by_abi.items()
    }
    if PYTHON_VERSION in by_abi:
        arms["DEFAULT"] = select(by_abi[PYTHON_VERSION])
    return select(arms)

def wheel_compat(by_abi):
    arms = {}
    for abi in PYTHON_VERSIONS:
        plats = by_abi.get(abi)
        if not plats:
            arms["//:py" + abi.replace(".", "")] = [":unsupported"]
        elif len(plats) < 3:
            p_arms = {plat: [] for plat in plats}
            p_arms["DEFAULT"] = [":unsupported"]
            arms["//:py" + abi.replace(".", "")] = select(p_arms)
        else:
            arms["//:py" + abi.replace(".", "")] = []
    default_plats = by_abi.get(PYTHON_VERSION)
    if not default_plats:
        arms["DEFAULT"] = [":unsupported"]
    elif len(default_plats) < 3:
        p_arms = {plat: [] for plat in default_plats}
        p_arms["DEFAULT"] = [":unsupported"]
        arms["DEFAULT"] = select(p_arms)
    else:
        arms["DEFAULT"] = []
    return select(arms)
