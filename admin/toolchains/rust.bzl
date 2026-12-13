load("@prelude//:native.bzl", "native")
load("@prelude//rust:rust_toolchain.bzl", "PanicRuntime", "RustToolchainInfo")
load(":rust_pins.bzl", "RUST_ARCHIVES", "RUST_DATE", "RUST_EDITION")

def _sysroot_impl(ctx):
    compiler = ctx.attrs.compiler[DefaultInfo].default_outputs[0]
    std = ctx.attrs.std[DefaultInfo].default_outputs[0]
    clippy = ctx.attrs.clippy[DefaultInfo].default_outputs[0]
    sysroot = ctx.actions.declare_output("sysroot", dir = True)
    merge = ctx.actions.write(
        "merge.sh",
        """#!/bin/sh
set -eu
mkdir -p "$4"
host=$(uname -s)
for s in "$1" "$2" "$3"; do
    case "$host" in
        Darwin) cp -cR "$s"/. "$4"/ 2>/dev/null || cp -R "$s"/. "$4"/ ;;
        Linux) cp -R --reflink=auto "$s"/. "$4"/ ;;
        *) cp -R "$s"/. "$4"/ ;;
    esac
done
""",
        is_executable = True,
    )
    ctx.actions.run([merge, compiler, std, clippy, sysroot.as_output()], category = "rust_sysroot")
    return [DefaultInfo(default_output = sysroot)]

_rust_sysroot = rule(
    impl = _sysroot_impl,
    attrs = {
        "compiler": attrs.dep(),
        "std": attrs.dep(),
        "clippy": attrs.dep(),
    },
)

def _rust_toolchain_impl(ctx):
    sysroot_override = ctx.attrs.sysroot_override
    sysroot = ctx.attrs.sysroot[DefaultInfo].default_outputs[0] if ctx.attrs.sysroot != None else None
    profile = ctx.attrs.profile
    flags = [
        "-Zthreads=4",
        "-Copt-level=0",
        "-Cembed-bitcode=no",
        "-Cdebug-assertions=on",
        "-Coverflow-checks=on",
        "-Ccodegen-units=256",
    ]
    if profile == "release":
        flags = ["-Zthreads=4", "-Copt-level=3", "-Cdebug-assertions=off", "-Coverflow-checks=off", "-Ccodegen-units=8"]
    elif profile == "tool":
        flags = ["-Zthreads=4", "-Copt-level=0", "-Cembed-bitcode=no", "-Cdebug-assertions=off", "-Coverflow-checks=off", "-Ccodegen-units=8"]
    elif profile != "dev":
        fail("unknown Rust profile: " + profile)
    if sysroot_override != "":
        compiler = RunInfo(args = [sysroot_override + "/bin/rustc"])
        rustdoc = RunInfo(args = [sysroot_override + "/bin/rustdoc"])
        clippy_driver = RunInfo(args = [sysroot_override + "/bin/clippy-driver"])
        sysroot_path = None
        bin_flags = []
        default_out = []
    else:
        compiler = RunInfo(args = [sysroot.project("bin/rustc")])
        rustdoc = RunInfo(args = [sysroot.project("bin/rustdoc")])
        clippy_driver = RunInfo(args = [sysroot.project("bin/clippy-driver")])
        sysroot_path = sysroot
        bin_flags = ["-Clto=thin"] if profile == "release" else []
        default_out = [sysroot]
    return [
        DefaultInfo(default_outputs = default_out),
        RustToolchainInfo(
            compiler = compiler,
            rustdoc = rustdoc,
            clippy_driver = clippy_driver,
            sysroot_path = sysroot_path,
            rustc_target_triple = ctx.attrs.triple,
            default_edition = RUST_EDITION,
            panic_runtime = PanicRuntime("unwind"),
            nightly_features = True,
            rustc_flags = flags,
            rustc_binary_flags = bin_flags,
            rustc_test_flags = bin_flags,
        ),
    ]

_rust_toolchain = rule(
    impl = _rust_toolchain_impl,
    attrs = {
        "sysroot": attrs.option(attrs.exec_dep(), default = None),
        "sysroot_override": attrs.string(default = ""),
        "triple": attrs.string(),
        "profile": attrs.string(),
    },
    is_toolchain_rule = True,
)

def pinned_rust_toolchain(name):
    cuda_sysroot = read_config("baux", "cuda_sysroot", "")
    for triple, hashes in RUST_ARCHIVES.items():
        for component, checksum in zip(["rustc", "rust-std", "clippy"], hashes):
            archive = "{}-nightly-{}".format(component, triple)
            native.http_archive(
                name = archive,
                urls = ["https://static.rust-lang.org/dist/{}/{}.tar.xz".format(RUST_DATE, archive)],
                sha256 = checksum,
                strip_prefix = archive + "/" + ({"rustc": "rustc", "rust-std": "rust-std-" + triple, "clippy": "clippy-preview"}[component]),
                has_content_based_path = True,
            )
    triple = select({
        "prelude//os:macos": "aarch64-apple-darwin",
        "prelude//os:linux": select({
            "prelude//cpu:arm64": "aarch64-unknown-linux-gnu",
            "prelude//cpu:x86_64": "x86_64-unknown-linux-gnu",
        }),
    })
    _rust_sysroot(
        name = name + "-sysroot",
        compiler = select_map(triple, lambda value: ":rustc-nightly-" + value, recurse = True),
        std = select_map(triple, lambda value: ":rust-std-nightly-" + value, recurse = True),
        clippy = select_map(triple, lambda value: ":clippy-nightly-" + value, recurse = True),
    )
    _rust_toolchain(
        name = name,
        triple = triple,
        sysroot = None if cuda_sysroot != "" else ":" + name + "-sysroot",
        sysroot_override = cuda_sysroot,
        # Execution dependencies (build scripts, proc macros, packagers) do not
        # ship in the library. Keep them shared across dev/release builds.
        profile = select({
            ":build-tool": "tool",
            "root//:release-mode": "release",
            "DEFAULT": "dev",
        }),
        visibility = ["PUBLIC"],
    )
