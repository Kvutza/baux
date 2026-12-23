"""Workspace test dependencies that Reindeer does not export from dev-deps."""

load("@prelude//:native.bzl", "native")

def test_aliases():
    # Cargo pins baux/fbt tests to rand 0.8 and rand_chacha 0.3.1.
    # miniz_oxide used to need a hand alias here; hegeltest-c 0.53.5 depends
    # on it normally, so Reindeer now exports it from rust/BUCK directly.
    native.alias(
        name = "rand_chacha",
        actual = ":rand_chacha-0.3",
        visibility = ["PUBLIC"],
    )
