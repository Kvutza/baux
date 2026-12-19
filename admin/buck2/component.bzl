load("@prelude//:native.bzl", "native")
load("//admin:targets.bzl", "RUST_EDITION")
load("//admin/buck2:reindeer_rules.bzl", "app_rust_library", "app_rust_test")

def component(name, deps = [], test_deps = [], rustc_flags = None):
    """One workspace library with a colocated test harness."""
    srcs = glob(["src/**/*.rs", "src/**/*.metal", "src/**/*.toml"])
    native.filegroup(name = "source", srcs = srcs + ["Cargo.toml"], visibility = ["PUBLIC"])
    for rule, suffix, edges in [
        (app_rust_library, "", deps),
        (app_rust_test, "-unit", deps + test_deps),
    ]:
        rule(
            crate = name.replace("-", "_"),
            crate_root = "src/lib.rs",
            deps = edges,
            edition = RUST_EDITION,
            name = name + suffix,
            rustc_flags = rustc_flags,
            srcs = srcs,
            visibility = ["PUBLIC"],
        )
