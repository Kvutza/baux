"""Exercise build setup in an isolated checkout with no developer tools on PATH."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BuildBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="baux-bootstrap-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (
            "baux",
            "admin/tools/build-wheels",
            "admin/tools/pixiw",
            "admin/tools/pixi",
        ):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name in (
            "bash",
            "sh",
            "cat",
            "dirname",
            "mkdir",
            "mktemp",
            "rm",
            "cp",
            "basename",
        ):
            (self.bin / name).symlink_to(shutil.which(name))
        self.script("bin/uname", 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac')
        self.script(
            "admin/tools/buck2-wheel-verify",
            """
mode=smoke
[ "$#" -eq 0 ] || mode=$1
echo "verify:$BAUX_PYTHON_VERSION:$mode:$BAUX_PYTHON" >> events
""",
        )
        # ./baux always runs the Buck2 wrapper before dispatching to the CLI.
        # Bootstrap isolates that behind a stub CLI that matches clap enough for
        # build/--help, then falls through to the wheel-build stub for `build`.
        self.script(
            "fake-baux-cli",
            """
cmd=${1:-}
[ -n "$cmd" ] || exit 2
shift
case "$cmd" in
    build)
        tests=0
        out=dist
        out_set=0
        while [ "$#" -gt 0 ]; do
            case "$1" in
                -h|--help) exit 0 ;;
                --tests)
                    [ "$tests" -eq 0 ] || exit 2
                    tests=1
                    shift
                    ;;
                --distribution)
                    shift
                    ;;
                --out)
                    [ "$#" -ge 2 ] || exit 2
                    [ -n "$2" ] || exit 2
                    case "$2" in -*) exit 2 ;; esac
                    [ "$out_set" -eq 0 ] || exit 2
                    out=$2
                    out_set=1
                    shift 2
                    ;;
                *) exit 2 ;;
            esac
        done
        if [ "$tests" -eq 1 ]; then
            exec bash admin/tools/build-wheels "$out" full
        fi
        exec bash admin/tools/build-wheels "$out" smoke
        ;;
    runs)
        case "${1:-}" in
            -h|--help)
                cat <<'EOF'
Browse, diff, and serve saved experiment runs

Usage: ./baux runs [OPTIONS]
EOF
                exit 0
                ;;
            *) exit 2 ;;
        esac
        ;;
    *)
        for arg in "$@"; do
            case "$arg" in -h|--help) exit 0 ;; esac
        done
        exit 2
        ;;
esac
""",
        )
        self.script(
            "admin/tools/buck2w",
            """
if [ "${1:-}" = run ]; then
    while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
        shift
    done
    [ "${1:-}" = "--" ] || exit 2
    shift
    exec ./fake-baux-cli "$@"
fi
case " $* " in
    *" --show-full-output "*)
        case " $* " in
            *" //rust/crates/cli:baux "*)
                echo "root//rust/crates/cli:baux ./fake-baux-cli"
                exit 0
                ;;
        esac
        ;;
esac
echo build >> events
printf '%s\n' "$*" >> buck-invocations
report=
while [ "$#" -gt 0 ]; do
    case "$1" in
        --build-report) report=$2; shift;;
    esac
    shift
done
[ -n "$report" ] || {
    echo "buck2w stub: missing --build-report" >&2
    exit 2
}
case "$(uname -s):$(uname -m)" in
    Darwin:arm64) tag=macosx_11_0_arm64; plat=osx-arm64;;
    Linux:x86_64) tag=manylinux_2_28_x86_64; plat=linux-x86_64;;
    Linux:aarch64 | Linux:arm64) tag=manylinux_2_28_aarch64; plat=linux-aarch64;;
esac
w315="baux-0.0.0-cp315-cp315-$tag.whl"
w314="baux-0.0.0-cp314-cp314-$tag.whl"
w313="baux-0.0.0-cp313-cp313-$tag.whl"
w312="baux-0.0.0-cp312-cp312-$tag.whl"
: > "$w315"
: > "$w314"
: > "$w313"
: > "$w312"
for pair in 3.15:315 3.14:314 3.13:313 3.12:312; do
    ver=${pair%:*}
    nodot=${pair#*:}
    envdir="$PWD/buck-testenv/py$nodot-$plat"
    mkdir -p "$envdir/bin"
    if [ ! -f "$envdir/bin/python$ver" ]; then
        cp python-stub "$envdir/bin/python$ver"
    fi
done
cat > "$report" <<EOF
{"results":{
  "root//:wheel-py315":{"outputs":{"DEFAULT":["$w315"]}},
  "root//:wheel-py314":{"outputs":{"DEFAULT":["$w314"]}},
  "root//:wheel-py313":{"outputs":{"DEFAULT":["$w313"]}},
  "root//:wheel-py312":{"outputs":{"DEFAULT":["$w312"]}},
  "root//admin/buck2/pythondeps:testenv-py315-$plat":{"outputs":{"DEFAULT":["$PWD/buck-testenv/py315-$plat"]}},
  "root//admin/buck2/pythondeps:testenv-py314-$plat":{"outputs":{"DEFAULT":["$PWD/buck-testenv/py314-$plat"]}},
  "root//admin/buck2/pythondeps:testenv-py313-$plat":{"outputs":{"DEFAULT":["$PWD/buck-testenv/py313-$plat"]}},
  "root//admin/buck2/pythondeps:testenv-py312-$plat":{"outputs":{"DEFAULT":["$PWD/buck-testenv/py312-$plat"]}}
}}
EOF
""",
        )
        # The interpreter stub handles the readiness probe and report extraction.
        self.script(
            "python-stub",
            f"""
case "$2" in
    3.*) [ ! -f "$0.broken" ]; exit $?;;
    *) exec "{sys.executable}" - "$2" "$3";;
esac
""",
        )
        self.script(
            "tool-stub",
            'echo "tool:$0:$1" >> events',
        )
        self.script(
            "fake-pixi",
            """
echo "pixi:$*" >> events
[ "${FAIL_INSTALL:-0}" = 0 ] || exit 42
environment=$3
bin=".pixi/envs/$environment/bin"
mkdir -p "$bin"
for tool in auditwheel patchelf readelf; do
    cp tool-stub "$bin/$tool"
done
""",
        )
        self.script(
            "admin/tools/bootstrap-dotslash",
            """
echo dotslash >> events
mkdir -p .buck2-tools/bin
cp dotslash-stub .buck2-tools/bin/dotslash
""",
        )
        self.script("dotslash-stub", 'shift\nexec ./fake-pixi "$@"')
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("BAUX_")}
        self.env["PATH"] = str(self.bin)

    def script(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def prepare_python(self):
        for ver in ("3.15", "3.14", "3.13", "3.12"):
            nodot = ver.replace(".", "")
            directory = self.root / "overrides" / f"py{nodot}"
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / "python-stub", directory / "python")

    def run_build(self, *args):
        return subprocess.run(
            [str(self.root / "baux"), "build", "--distribution", *args],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=30,
        )

    def events(self):
        path = self.root / "events"
        return path.read_text().splitlines() if path.exists() else []

    def buck_invocations(self):
        path = self.root / "buck-invocations"
        return path.read_text().splitlines() if path.exists() else []

    def test_freshbuild(self):
        first = self.run_build("--out", "output with spaces")
        self.assertEqual(first.returncode, 0, first.stderr)
        events = self.events()
        self.assertFalse(any("pixi" in line or "dotslash" in line for line in events))
        self.assertEqual(events.count("build"), 1)
        assert_builds(self, self.buck_invocations(), include_testenvs=True)
        self.assertEqual(
            [
                ":".join(line.split(":")[:3])
                for line in events
                if line.startswith("verify:")
            ],
            [
                "verify:3.15:smoke",
                "verify:3.14:smoke",
                "verify:3.13:smoke",
                "verify:3.12:smoke",
            ],
        )

    def test_fullmatrix(self):
        result = self.run_build("--tests")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [
                ":".join(line.split(":")[:3])
                for line in self.events()
                if line.startswith("verify:")
            ],
            [
                "verify:3.15:--tests",
                "verify:3.14:--tests",
                "verify:3.13:--tests",
                "verify:3.12:--tests",
            ],
        )

    def test_pixi(self):
        self.script("bin/uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac')
        (self.bin / "pixi").symlink_to(self.root / "fake-pixi")
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dotslash", self.events())
        self.assertEqual(
            [line for line in self.events() if line.startswith("pixi:")],
            ["pixi:install --environment baux-py314"],
        )

    def test_install(self):
        self.script("bin/uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac')
        self.env["FAIL_INSTALL"] = "1"
        result = self.run_build()
        self.assertEqual(result.returncode, 42, result.stderr)
        self.assertNotIn("build", self.events())

    def test_incompleteenv(self):
        env_dir = self.root / "buck-testenv/py314-osx-arm64/bin"
        env_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.root / "python-stub", env_dir / "python3.14")
        (env_dir / "python3.14.broken").touch()
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pyproject.toml", result.stderr)

    def test_badenv(self):
        self.env["BAUX_PYTHON_315"] = "missing-python"
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("BAUX_PYTHON_315", result.stderr)
        self.assertEqual(self.events(), [])

    def test_missingdep(self):
        override = self.root / "bad-py314"
        # Execute the real readiness probe with only requests unavailable.
        self.script(
            "bad-py314",
            f"""
case "$2" in
    3.*) exec "{sys.executable}" -c '
import importlib.util
import sys
sys.version_info = (3, 14)
sys.platform = "darwin"
importlib.util.find_spec = lambda name: None if name == "requests" else object()
exec(sys.stdin.read())
' "$2";;
    *) exec "{sys.executable}" - "$2" "$3";;
esac
""",
        )
        self.env["BAUX_PYTHON_314"] = str(override)
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("BAUX_PYTHON_314", result.stderr)
        self.assertEqual(self.events(), [])

    def test_wrongpython(self):
        version = "315" if sys.version_info[:2] != (3, 15) else "314"
        self.env[f"BAUX_PYTHON_{version}"] = sys.executable
        self.env["PYTHONOPTIMIZE"] = "1"
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"BAUX_PYTHON_{version}", result.stderr)
        self.assertEqual(self.events(), [])

    def test_default(self):
        self.prepare_python()
        self.env["BAUX_PYTHON_315"] = "overrides/py315/python"
        marker = self.root / "overrides/py315/python.broken"
        marker.touch()
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(marker.exists())
        self.assertEqual(self.events(), [])

    def test_spaced(self):
        override = self.root / "custom python"
        shutil.copy2(self.root / "python-stub", override)
        self.env["BAUX_PYTHON_315"] = str(override)
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(line.startswith("pixi:") for line in self.events()))
        cmd = self.buck_invocations()[0]
        self.assertNotIn("testenv-py315", cmd)
        self.assertIn("testenv-py314-osx-arm64", cmd)

    def test_envpython(self):
        self.env["BAUX_PYTHON"] = str(self.root / "python-stub")
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events().count("build"), 1)
        assert_builds(self, self.buck_invocations(), include_testenvs=False)
        self.assertNotIn("testenv-", self.buck_invocations()[0])
        self.assertFalse(any(line.startswith("pixi:") for line in self.events()))

    def test_linux(self):
        self.script("bin/uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac')
        for tool in ("auditwheel", "patchelf", "readelf"):
            self.script(f"bin/{tool}", f'echo "{tool}:$0:$1" >> events')
        self.script(
            "admin/tools/buck2-wheel-verify",
            'echo "verifier-tool:$(command -v auditwheel)" >> events',
        )
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("pixi" in line for line in self.events()))
        self.assertEqual(
            [
                line.replace(str(self.root) + "/", "")
                for line in self.events()
                if line != "build"
            ],
            [
                event
                for _ in range(4)
                for event in (
                    "auditwheel:bin/auditwheel:repair",
                    "auditwheel:bin/auditwheel:show",
                    "verifier-tool:bin/auditwheel",
                )
            ],
        )

    def test_version(self):
        self.env["BAUX_PYTHON"] = str(self.root / "python-stub")
        self.env["BAUX_PYTHON_315"] = "missing-python"
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("BAUX_PYTHON_315", result.stderr)
        self.assertEqual(self.events(), [])

    def test_helpoptions(self):
        self.assertEqual(self.run_build("--help").returncode, 0)
        for args in (
            ("--bad",),
            ("--out",),
            ("--out", ""),
            ("--out", "--tests"),
            ("--tests", "--tests"),
            ("--out", "dist", "--out", "other"),
        ):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_build(*args).returncode, 0)
                self.assertEqual(self.events(), [])

    def test_help(self):
        result = subprocess.run(
            [str(self.root / "baux"), "runs", "--help"],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Browse, diff, and serve saved experiment runs", result.stdout)
        self.assertIn("Usage: ./baux runs", result.stdout)


def assert_builds(test, invocations, *, include_testenvs=True):
    test.assertEqual(len(invocations), 1)
    command = invocations[0]
    for target in (
        "//:wheel-py315",
        "//:wheel-py314",
        "//:wheel-py313",
        "//:wheel-py312",
    ):
        test.assertIn(target, command)
    if include_testenvs:
        for short in ("315", "314", "313", "312"):
            test.assertIn(
                f"//admin/buck2/pythondeps:testenv-py{short}-osx-arm64", command
            )


if __name__ == "__main__":
    unittest.main()
