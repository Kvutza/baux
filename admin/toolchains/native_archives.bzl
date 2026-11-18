load("@prelude//:native.bzl", "native")

# LLVM binaries: hermeticbuild/hermetic-llvm, release llvm-22.1.8-1.
# Linux executables are statically linked against musl, independent of host glibc.
_LLVM = {
    "macos-arm64": ("darwin-arm64", "53b7a8a8d4ff638c967e8cc4d19a796a82e1e082289afb2f1e30ca7432435b11"),
    "linux-x86_64": ("linux-amd64-musl", "89f29294a584267251edac00ab723a0a74514b8e1acb7f036840d13635c66bfa"),
    "linux-aarch64": ("linux-arm64-musl", "2914968f1fff964c654627599d15ade423e17ed310b09e2d6b61e82c16a1993d"),
}

# Standalone Python 3.14 provides zstd extraction without host Python or unzstd.
_UNPACK_PYTHON = {
    "aarch64-apple-darwin": "4632cb1a6edad9e73d3c81b6d2e69131637d995173e3e85005df14102b0592ba",
    "x86_64-unknown-linux-gnu": "3959f92825141e04adf44982d3a83ee57af0877e893b0796e04c1468749d9b04",
    "aarch64-unknown-linux-gnu": "8a0798baa8a2c27b5751d590aced543eaa85e20b3f73d93c1af049688acdc9c5",
}

# Conda-forge data packages, pinned independently of Pixi. GCC 8.5 headers and
# startup objects use the existing tested GCC runtime and glibc 2.28 sysroot.
_SDK = {
    "x86_64": [
        ("linux-64/libgcc-16.2.0-ha9f2e26_4.conda", "24090e675d34403b4ee1cd4372d8f6c0937da7ecfd66a19a57cac2ed0f4ea793"),
        ("linux-64/libgcc-devel_linux-64-8.5.0-ha5d7ed8_19.tar.bz2", "b5ac7b49304140e55cb4cdf6936a93ac800c59609f9c51965c761cf4dcf85830"),
        ("linux-64/libstdcxx-16.2.0-h934c35e_4.conda", "40b792b0186c1e8859280a1f6f19a54fc50a11b32724fc7b637009c1a9bd302b"),
        ("linux-64/libstdcxx-devel_linux-64-8.5.0-ha5d7ed8_19.tar.bz2", "4a97d23fd7fafc3e0c8b28e9957efdb0b01984b8c19924816b664a05e9c4684d"),
        ("noarch/kernel-headers_linux-64-4.18.0-he073ed8_9.conda", "41557eeadf641de6aeae49486cef30d02a6912d8da98585d687894afd65b356a"),
        ("noarch/sysroot_linux-64-2.28-h4ee821c_9.conda", "c47299fe37aebb0fcf674b3be588e67e4afb86225be4b0d452c7eb75c086b851"),
    ],
    "aarch64": [
        ("linux-aarch64/libgcc-16.2.0-h205dda4_4.conda", "a132d78d49d0fa0a08e9e2a77528a12d974e8e123bc32895c0bd0a737b8abd89"),
        ("linux-aarch64/libgcc-devel_linux-aarch64-8.5.0-ha065938_19.tar.bz2", "25733f02509e3931389296dc565e8f2aaa30996272a9f06460384c5225c4c795"),
        ("linux-aarch64/libstdcxx-16.2.0-hef695bb_4.conda", "84d2b667bce6549325243235952110b1849ff2dfd7091a1479108930b88057d5"),
        ("linux-aarch64/libstdcxx-devel_linux-aarch64-8.5.0-ha065938_19.tar.bz2", "5565b07af9453e9a9cb8a0c8bcc734ac5ee53eab7f7a2d09b9c15dbe8918f9ad"),
        ("noarch/kernel-headers_linux-aarch64-4.18.0-h05a177a_9.conda", "5d224bf4df9bac24e69de41897c53756108c5271a0e5d2d2f66fd4e2fbc1d84b"),
        ("noarch/sysroot_linux-aarch64-2.28-h585391f_9.conda", "1bd2db6b2e451247bab103e4a0128cf6c7595dd72cb26d70f7fadd9edd1d1bc3"),
    ],
}

def _unpack_impl(ctx):
    python = ctx.attrs.python[DefaultInfo].default_outputs[0]
    click = ctx.attrs.click[DefaultInfo].default_outputs[0]
    output = ctx.actions.declare_output("prefix", dir = True)
    command = cmd_args("env", cmd_args(click, format = "PYTHONPATH={}"), python.project("bin/python3"), ctx.attrs.script)
    if ctx.attrs.sdk:
        command.add("--sdk")
    command.add(output.as_output())
    for archive in ctx.attrs.archives:
        command.add(archive[DefaultInfo].default_outputs[0])
    # Keep the interpreter's shared libraries and standard library materialized.
    command.add(cmd_args(hidden = [python, click]))
    ctx.actions.run(command, category = "native_unpack")
    return [DefaultInfo(default_output = output)]

_unpack = rule(
    impl = _unpack_impl,
    attrs = {
        "archives": attrs.list(attrs.dep()),
        "click": attrs.dep(),
        "python": attrs.exec_dep(),
        "script": attrs.source(),
        "sdk": attrs.bool(default = False),
    },
)

def native_archives():
    native.http_file(
        name = "click-wheel",
        urls = ["https://files.pythonhosted.org/packages/58/50/6c0d534c5f134586a8e1ba4e330569e32f057e33372ae556463212fb4cd3/click-8.5.0-py3-none-any.whl"],
        sha256 = "255bc9599cf7748b4b1a446ccc735421bd08a2ae529a8b88597d3de5664ee360",
        out = "click-8.5.0-py3-none-any.whl",
    )
    for triple, checksum in _UNPACK_PYTHON.items():
        native.http_archive(
            name = "native-unpack-python-" + triple,
            urls = ["https://github.com/astral-sh/python-build-standalone/releases/download/20260901/cpython-3.14.7%2B20260901-" + triple + "-install_only_stripped.tar.gz"],
            sha256 = checksum,
            strip_prefix = "python",
        )
    python = select({
        "prelude//os:macos": ":native-unpack-python-aarch64-apple-darwin",
        "prelude//os:linux": select({
            "prelude//cpu:x86_64": ":native-unpack-python-x86_64-unknown-linux-gnu",
            "prelude//cpu:arm64": ":native-unpack-python-aarch64-unknown-linux-gnu",
        }),
    })
    for platform, (suffix, checksum) in _LLVM.items():
        name = "llvm-" + platform
        native.http_file(
            name = name + "-download",
            urls = ["https://github.com/hermeticbuild/hermetic-llvm/releases/download/llvm-22.1.8-1/llvm-toolchain-minimal-22.1.8-" + suffix + ".tar.zst"],
            sha256 = checksum,
            out = "llvm.tar.zst",
        )
        _unpack(
            name = name,
            archives = [":" + name + "-download"],
            click = ":click-wheel",
            python = python,
            script = "native_unpack.py",
            visibility = ["PUBLIC"],
        )
    for arch, packages in _SDK.items():
        downloads = []
        for path, checksum in packages:
            filename = path.split("/")[-1]
            name = "sdk-" + filename
            native.http_file(
                name = name,
                urls = ["https://conda.anaconda.org/conda-forge/" + path],
                sha256 = checksum,
                out = filename,
            )
            downloads.append(":" + name)
        _unpack(
            name = "sdk-linux-" + arch,
            archives = downloads,
            click = ":click-wheel",
            python = python,
            script = "native_unpack.py",
            sdk = True,
            visibility = ["PUBLIC"],
        )

# Hermetic CPython bundles (astral-sh/python-build-standalone 20261211,
# install_only) consumed as test interpreters via //admin/buck2/pythondeps
# testenv genrules. Pins are per-ABI x platform triples.
_PYTHON_BUNDLES = {
    "3.12": ("3.12.16", {
        "aarch64-apple-darwin": "d23c2f686408b109ed02e3ad3aa23cbd7dcc2da2cc98b52a7992f1b368a74d97",
        "aarch64-unknown-linux-gnu": "8a128b065cf47c8bc1a1d2174b590e5a0243f0d9fb70387b006d78129f4934a1",
        "x86_64-unknown-linux-gnu": "cd959f38722c05b785b263c2514ef9fae32ee0f216de415986e673d6af73dda7",
    }),
    "3.13": ("3.13.18", {
        "aarch64-apple-darwin": "137a78fae17e63f1e099bb4efb721bcdd71325ad56bb2d548611a641e794f26f",
        "aarch64-unknown-linux-gnu": "59aac76a6fee75a5f3cfc02176f345cd1b92c2efface53d172c44844cb698d7a",
        "x86_64-unknown-linux-gnu": "edb354775570823a7f1e9beb417e53fa74463e194540178808eb6392bce02277",
    }),
    "3.14": ("3.14.11", {
        "aarch64-apple-darwin": "a1dc7f402ad6c4939b080bf2d63ba9cd2b1a47d33d21402cec1f97c58a5d89f6",
        "aarch64-unknown-linux-gnu": "5416bb5c6e1cb853ef869b20773c46a42ae5b89c32b3d5290b2b897d908311b1",
        "x86_64-unknown-linux-gnu": "f6950575f0de7fd0ef59a93842fbaa104d1261b72c5264e03ca36bd5ffb08b09",
    }),
    "3.15": ("3.15.3", {
        "aarch64-apple-darwin": "6481800a99099ac2ec9fb995eb5ac4e44fd978d810219dfcce38a44e1cf20927",
        "aarch64-unknown-linux-gnu": "786cb313810cb278545221609c69a71f199291d39e3ffa34101d6d739fb9ac31",
        "x86_64-unknown-linux-gnu": "26f40486b03841eb86fe056e5e8d264b6f54d9ce7f6159dd50f81e37b3a7684d",
    }),
}

_BUNDLE_PLATFORMS = {
    "osx-arm64": "aarch64-apple-darwin",
    "linux-x86_64": "x86_64-unknown-linux-gnu",
    "linux-aarch64": "aarch64-unknown-linux-gnu",
}

def python_bundles():
    for version, (full, triples) in _PYTHON_BUNDLES.items():
        short = version.replace(".", "")
        for plat, triple in _BUNDLE_PLATFORMS.items():
            archive = "python-" + short + "-" + plat + "-archive"
            native.http_archive(
                name = archive,
                urls = ["https://github.com/astral-sh/python-build-standalone/releases/download/20261211/cpython-" + full + "%2B20261211-" + triple + "-install_only.tar.gz"],
                sha256 = triples[triple],
                strip_prefix = "python",
            )
            native.python_runtime_bundle(
                name = "py" + short + "-" + plat,
                include = "include/python" + version,
                install_root = ":" + archive,
                py_bin = "bin/python" + version,
                py_version = version,
                stdlib = "lib/python" + version,
                visibility = ["PUBLIC"],
            )
