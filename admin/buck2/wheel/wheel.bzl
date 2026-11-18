load("@prelude//:native.bzl", "native")

def _python_site_impl(ctx: AnalysisContext) -> list[Provider]:
    symlinks = {}
    pkg = ctx.attrs.package
    pkg_prefix = "python/" + pkg + "/"
    for src in ctx.attrs.python_srcs:
        rel = src.short_path
        if rel.startswith(pkg_prefix):
            rel = rel[len(pkg_prefix):]
        symlinks[pkg + "/" + rel] = src
    fix_prefix = "tests/fixtures/"
    for fix in ctx.attrs.fixture_srcs:
        rel = fix.short_path
        if rel.startswith(fix_prefix):
            rel = rel[len(fix_prefix):]
        symlinks[pkg + "/_fixtures/trajectories/" + rel] = fix
    ext = ctx.attrs.extension[DefaultInfo].default_outputs[0]
    symlinks[pkg + "/baux_rust" + ctx.attrs.extension_suffix] = ext
    for lib in ctx.attrs.runtime_libraries:
        art = lib[DefaultInfo].default_outputs[0]
        base = art.basename
        if base.endswith(".dylib") or base == "hlo_import" or ".so" in base:
            symlinks[pkg + "/.dylibs/" + base] = art
    out = ctx.actions.symlinked_dir("site", symlinks)
    return [DefaultInfo(default_output = out)]

python_site_tree = rule(
    impl = _python_site_impl,
    attrs = {
        "extension": attrs.dep(),
        "extension_suffix": attrs.string(),
        "fixture_srcs": attrs.list(attrs.source()),
        "package": attrs.string(),
        "python_srcs": attrs.list(attrs.source()),
        "runtime_libraries": attrs.list(attrs.dep(), default = []),
    },
)

def python_wheel(
        name,
        extension,
        extension_suffix,
        fixture_srcs,
        license,
        notice,
        package,
        platform_tag,
        python_abi,
        python_requires,
        python_srcs,
        readme,
        runtime_libraries,
        target_compatible_with,
        version):
    """Builds a deterministic version-specific CPython wheel."""
    filename = "{}-{}-{}-{}-{}.whl".format(
        package,
        version,
        python_abi,
        python_abi,
        platform_tag,
    )
    native.genrule(
        name = name,
        srcs = python_srcs + fixture_srcs + runtime_libraries + [extension, license, notice, readme],
        out = filename,
        cmd = " ".join([
            "$(exe //admin/buck2/wheel:pack)",
            "--src-dir",
            "$SRCDIR",
            "--out",
            "$OUT",
            "--package",
            package,
            "--version",
            version,
            "--platform-tag",
            platform_tag,
            "--python-abi",
            python_abi,
            "--python-requires",
            "'{}'".format(python_requires),
            "--readme",
            readme,
            "--extension-suffix",
            extension_suffix,
        ]),
        target_compatible_with = target_compatible_with,
        visibility = ["PUBLIC"],
    )
