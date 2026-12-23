load("@prelude//:native.bzl", "native")

def cuda_oxide(
        name,
        package,
        extension,
        spine,
        runner,
        corpus,
        sources,
        parity,
        click,
        python_abi,
        python_requires):
    """Package native Buck2 CUDA-Oxide outputs into a CPython Linux wheel."""
    wheel = name + "-wheel"
    release_version = read_config("baux", "release_version", "0.0.8")
    cuda_arch = read_config("baux", "cuda_arch", "sm_80")
    arch_tag = cuda_arch.replace("sm_", "")
    filename = "baux-{}+cuda{}-{}-{}-manylinux_2_28_x86_64.whl".format(
        release_version,
        arch_tag,
        python_abi,
        python_abi,
    )
    python_version = "{}.{}".format(python_abi[2], python_abi[3:])
    gen_srcs = {
        "click": click,
        "package": package,
    }
    for key, label in sources.items():
        gen_srcs[key] = label
    native.genrule(
        name = wheel,
        srcs = gen_srcs,
        outs = {
            "wheel": [filename],
            "spine": ["bin/baux-cuda"],
            "runner": ["bin/baux"],
            "corpus": ["bin/baux-corpus"],
        },
        default_outs = [filename],
        cmd = " ".join([
            "set -euo pipefail;",
            "python3 --version | grep -q '^Python {}\\.';".format(python_version),
            "OUT_DIR=$PWD/$OUT;",
            "OUT_FILE=$OUT_DIR/{};".format(filename),
            "CLICK=$PWD/$(location {});".format(click),
            "EXT=$PWD/$(location {});".format(extension),
            "SPINE=$PWD/$(location {});".format(spine),
            "RUNNER=$PWD/$(location {});".format(runner),
            "CORPUS=$PWD/$(location {});".format(corpus),
            "mkdir -p $OUT_DIR/bin;",
            "cp $SPINE $OUT_DIR/bin/baux-cuda;",
            "cp $RUNNER $OUT_DIR/bin/baux;",
            "cp $CORPUS $OUT_DIR/bin/baux-corpus;",
            "ROOT=$TMP/repo;",
            "mkdir -p $ROOT;",
            "cp -R $(location {})/. $ROOT/;".format(package),
            "find $SRCDIR -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 > $TMP/source.sha256;",
            "cd $ROOT;",
            "PYTHONPATH=$CLICK python3 admin/ops/cuda_wheel.py",
            "$EXT",
            "$OUT_DIR/bin/baux",
            "$OUT_DIR/bin/baux-corpus",
            "$OUT_DIR/bin/baux-cuda",
            "$TMP/source.sha256",
            "$TMP/wheel --root $ROOT --version {} --python-abi {} --python-requires '{}' --cuda-arch {};".format(
                release_version,
                python_abi,
                python_requires,
                cuda_arch,
            ),
            "mkdir -p ${OUT_FILE%/*};",
            "cp $TMP/wheel/*.whl $OUT_FILE",
        ]),
        target_compatible_with = [
            "prelude//cpu/constraints:x86_64",
            "prelude//os/constraints:linux",
        ],
        visibility = ["PUBLIC"],
    )
    native.genrule(
        name = name + "-parity",
        srcs = [parity],
        out = "bf16-parity.txt",
        cmd = " ".join([
            "set -euo pipefail;",
            "python3 -m pip install --quiet --no-deps",
            "--target $TMP/site $(location :{});".format(wheel),
            "PYTHONPATH=$TMP/site python3 $SRCDIR/admin/ops/bf16_parity.py > $OUT",
        ]),
        target_compatible_with = [
            "prelude//cpu/constraints:x86_64",
            "prelude//os/constraints:linux",
        ],
        visibility = ["PUBLIC"],
    )
