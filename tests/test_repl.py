"""End-to-end verification of the browser WASM ``baux`` backend and asset builder."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

from tests.repl_driver import (
    REPO_ROOT,
    WASM_SO_ARCNAME,
    WASM_SO_NAME,
    PyodideSession,
    doc_snippets,
    has_wasm,
    ml_presets,
    oxcaml_js,
    pyodide_dir,
    repl_assets,
    wasm_so,
    zip_bytes,
)

NATIVE_INSPECT_DIR = Path(tempfile.gettempdir()) / "baux_native_inspect"
FORBIDDEN_WASM_SHIMS = (
    "rust_wasm.py",
    "oxcaml_wasm.py",
    "_oxcaml_wasm.py",
    "bx.py",
)

_NODE_PYODIDE_HARNESS = r"""
const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");

const oxcamlPath = process.env.BAUX_OXCAML_JS;
const loadedOxcaml = require(oxcamlPath);
if (!globalThis.BauxOxcaml && loadedOxcaml) {
  globalThis.BauxOxcaml = loadedOxcaml.BauxOxcaml || loadedOxcaml;
}
globalThis._baux_oxcaml = globalThis.BauxOxcaml;

const pyodideDir = process.env.BAUX_PYODIDE_DIR;
const { loadPyodide } = require(path.join(pyodideDir, "pyodide.js"));

function registerWebGpuTestStubs(pyodide) {
  const mod = pyodide._module;
  if (!mod) {
    return;
  }
  const makeStub = (sig, rc) => {
    const fn = () => rc;
    fn.sig = sig;
    return fn;
  };
  const symbols = {
    bauxgpu_available: makeStub("i", 0),
    bauxgpu_alloc: makeStub("ii", 0),
    bauxgpu_free: makeStub("ii", 2),
    bauxgpu_readf32: makeStub("iiii", 2),
    bauxgpu_exactdist: makeStub("iiiiiiii", 2),
    bauxgpu_knntopk: makeStub("iiiiiiii", 2),
    bauxgpu_posterior: makeStub("iiiiiiifffiiiiiiiii", 2),
    bauxgpu_denseapply: makeStub("iiiiiiii", 2),
    bauxgpu_densedist2: makeStub("iiiiiii", 2),
    bauxgpu_weightselect: makeStub("iiiiifffiiiiiii", 2),
  };
  if (typeof mod.mergeLibSymbols === "function") {
    mod.mergeLibSymbols(symbols, "bauxgpu");
  }
  for (const [k, v] of Object.entries(symbols)) {
    mod[k] = v;
  }
}

const DRIVER_PY = `
import io
import json
import os
import sys
import traceback

if "/home/pyodide/baux_pkg" not in sys.path:
    sys.path.insert(0, "/home/pyodide/baux_pkg")


def _baux_test_exec(src):
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    old_cwd = os.getcwd()
    sys.stdout = out_buf
    sys.stderr = err_buf
    ok = True
    try:
        os.chdir("/home/pyodide")
        ns = {"__name__": "__main__"}
        exec(compile(src, "<pyodide-test>", "exec"), ns, ns)
    except BaseException:
        ok = False
        traceback.print_exc(file=err_buf)
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
        try:
            os.chdir(old_cwd)
        except Exception:
            pass
    return json.dumps({
        "ok": ok,
        "stdout": out_buf.getvalue(),
        "stderr": err_buf.getvalue(),
    })
`;

async function main() {
  const indexURL = pyodideDir.endsWith(path.sep)
    ? pyodideDir
    : pyodideDir + path.sep;
  const pyodide = await loadPyodide({ indexURL });
  registerWebGpuTestStubs(pyodide);
  await pyodide.loadPackage(["numpy"]);

  const zipRaw = fs.readFileSync(process.env.BAUX_PY_ZIP);
  const zipBuf = new Uint8Array(zipRaw.buffer, zipRaw.byteOffset, zipRaw.byteLength);
  pyodide.FS.mkdirTree("/home/pyodide/baux_pkg");
  pyodide.unpackArchive(zipBuf, "zip", { extractDir: "/home/pyodide/baux_pkg" });

  const soPath =
    "/home/pyodide/baux_pkg/baux/bx.cpython-312-wasm32-emscripten.so";
  if (pyodide.FS.analyzePath(soPath).exists) {
    if (pyodide._api && typeof pyodide._api.loadDynlib === "function") {
      await pyodide._api.loadDynlib(soPath, false);
    } else if (typeof pyodide.loadDynamicLibrary === "function") {
      await pyodide.loadDynamicLibrary(soPath, {
        loadAsync: true,
        nodelete: true,
        global: false,
        fs: pyodide.FS,
      });
    } else if (
      pyodide._module && typeof pyodide._module.loadDynamicLibrary === "function"
    ) {
      await pyodide._module.loadDynamicLibrary(soPath, {
        loadAsync: true,
        nodelete: true,
        allowUndefined: true,
        global: false,
        fs: pyodide.FS,
      });
    }
  }

  const envPath = process.env.BAUX_ENV_JSON;
  if (envPath && fs.existsSync(envPath)) {
    const envRaw = fs.readFileSync(envPath);
    pyodide.FS.writeFile(
      "/home/pyodide/baux_env.json",
      new Uint8Array(envRaw.buffer, envRaw.byteOffset, envRaw.byteLength)
    );
  }

  await pyodide.runPythonAsync(DRIVER_PY);
  const execFn = pyodide.globals.get("_baux_test_exec");

  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  process.stdout.write("__BAUX_PYODIDE_READY__\n");

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) {
      continue;
    }
    const req = JSON.parse(trimmed);
    const raw = execFn(req.code);
    process.stdout.write("__BAUX_PYODIDE_RESULT__:" + raw + "\n");
  }
}

main().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + "\n");
  process.exit(1);
});
""".lstrip()


def _stagezip(work: Path) -> Path:
    zip_path = work / "baux_py.zip"
    so_path = wasm_so()
    if so_path is not None:
        zip_path.write_bytes(zip_bytes(so_path))
        return zip_path
    staged_zip = REPO_ROOT / "forest/output/assets/baux_py.zip"
    if has_wasm(staged_zip):
        shutil.copy2(staged_zip, zip_path)
        return zip_path
    pytest.skip(
        f"Compiled {WASM_SO_ARCNAME} not yet built/staged; "
        "build //:baux-py-wasm or stage baux_py.zip first"
    )


@pytest.fixture(scope="module")
def pyodide_session(tmp_path_factory: pytest.TempPathFactory):
    if shutil.which("node") is None:
        pytest.skip("node executable unavailable for Pyodide runtime verification")
    pyodide_root = pyodide_dir()
    if pyodide_root is None:
        pytest.skip(
            "Offline Pyodide v0.27.5 cache not staged yet "
            "(.cache/baux/pyodide/v0.27.5 or forest/output/assets/pyodide)"
        )
    oxcaml_path = oxcaml_js()
    if oxcaml_path is None:
        pytest.skip("Compiled oxcaml_eval.js not staged yet; build admin/ui first")

    work = tmp_path_factory.mktemp("pyodide_runner")
    zip_path = _stagezip(work)
    env_json = next(
        (
            cand
            for cand in (
                REPO_ROOT / "forest/output/assets/baux_env.json",
                REPO_ROOT / ".cache/pages-bundle/assets/baux_env.json",
            )
            if cand.is_file()
        ),
        None,
    )
    session = PyodideSession(
        pyodide_root=pyodide_root,
        oxcaml_js=oxcaml_path,
        py_zip_path=zip_path,
        driver_js=work / "driver.js",
        env_json=env_json,
        harness=_NODE_PYODIDE_HARNESS,
    )
    try:
        yield session
    finally:
        session.close()


def test_ziphygiene(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        zip_bytes(tmp_path / "missing_bx.so")
    so_path = wasm_so()
    if so_path is None:
        pytest.skip(f"Compiled {WASM_SO_NAME} not found in buck-out or BAUX_WASM_SO")

    zip_a, zip_b = zip_bytes(so_path), zip_bytes(so_path)
    assert zip_a == zip_b and len(zip_a) > 50_000
    with zipfile.ZipFile(io.BytesIO(zip_a)) as zf:
        names = zf.namelist()
        assert WASM_SO_ARCNAME in names
        assert not any(name.endswith(FORBIDDEN_WASM_SHIMS) for name in names), (
            f"Found forbidden legacy WASM Python shim(s): "
            f"{[n for n in names if n.endswith(FORBIDDEN_WASM_SHIMS)]}"
        )
        for name in names:
            payload = zf.read(name)
            assert b"/Users/" not in payload, f"Machine path /Users/ leaked into {name}"
            assert b"/home/runner/" not in payload, (
                f"Runner path /home/runner/ leaked into {name}"
            )

    stage = tmp_path / "assets"
    summary = repl_assets(assets_dirs=[stage], wasm_so=so_path, zip_only=True)
    assert (stage / "baux_py.zip").is_file()
    manifest = json.loads((stage / "repl_manifest.json").read_text(encoding="utf-8"))
    assert manifest["baux_py_zip"]["sha256"] == summary["baux_py_zip"]["sha256"]


def test_docsnippets(pyodide_session: PyodideSession) -> None:
    snippets = doc_snippets()
    assert len(snippets) >= 6
    failures: list[str] = []
    for tree_name, idx, code in snippets:
        proc = pyodide_session.run_python(code)
        if proc.returncode != 0:
            failures.append(f"{tree_name}#{idx}:\n{proc.stderr}\n{proc.stdout}")
    assert not failures, "\n---\n".join(failures)


def test_wasmapi(pyodide_session: PyodideSession) -> None:
    script = """
import sys
import numpy as np
import baux
from baux import bx
from baux.benchmarks import synthetic

assert sys.platform == "emscripten"
assert not str(getattr(bx, "__file__", "")).endswith(".py")

caps = baux.capabilities()
assert [row.name for row in caps] == ["cpu", "cuda", "metal", "webgpu"]
assert "opencl" not in [row.name for row in caps]
assert caps[0].name == "cpu" and caps[0].available is True
webgpu_row = next(row for row in caps if row.name == "webgpu")
assert webgpu_row.compiled is True
assert "device_posterior" in webgpu_row.direct_operations

spec = baux.pytree_bounds(
    {
        "x0": (),
        "x1": baux.Log(1e-3, 1.0),
        "mode": baux.Categorical(["a", "b", "c"]),
    },
    low={"x0": -5.0},
    high={"x0": 5.0},
)
cfg = baux.lhd(4) | baux.enn() | baux.regions(count=2)
blank = baux.init(spec, cfg, seed=7)
state = blank
for _ in range(8):
    state, batch = baux.ask(state, 2)
    ys = np.array(
        [[-(float(p["x0"]) ** 2 + np.log10(float(p["x1"])) ** 2)] for p in batch.params]
    )
    state, _ = baux.tell(state, batch, ys)

assert state.num_observations == 16
assert state.best_y is not None and float(state.best_y) <= 0.0

state, pending = baux.ask(state, 2)
state = baux.cancel(state, [pending.ids[0]])
state = baux.complete(state, [pending.ids[1]], np.array([[-1.25]]))
assert state.num_observations == 17

blob = baux.freeze(state)
restored = baux.thaw(blank, blob)
assert restored.num_observations == state.num_observations
assert np.allclose(restored.best_y, state.best_y)

basis = baux.Stiefel.from_factors(
    np.array([[1.0, 0.2], [0.0, 1.0], [0.5, -0.3], [0.2, 0.4]])
)
assert basis.loadings.shape == (4, 2)
assert np.allclose(basis.loadings.T @ basis.loadings, np.eye(2), atol=1e-6)

manifold_spec = baux.pytree_bounds({
    "weights": baux.Simplex(4),
    "phase": baux.Periodic(0.0, 2 * np.pi),
})
st = baux.init(manifold_spec, pipe=baux.enn() | baux.ucb(), seed=11)
st, st_batch = baux.ask(st, 2)
for item in st_batch.params:
    w = np.asarray(item["weights"])
    assert w.shape == (4,) and np.isclose(np.sum(w), 1.0, atol=1e-6)
st_ys = np.array(
    [[-float(np.sum(np.asarray(item["weights"]) ** 2))] for item in st_batch.params]
)
st, _ = baux.tell(st, st_batch, st_ys)
assert st.num_observations == 2

try:
    baux.init(manifold_spec, pipe=baux.gp(), seed=11)
except RuntimeError as gp_exc:
    assert "Local Native" in str(gp_exc)
else:
    raise AssertionError("Expected GaussianProcess/gp to be disabled in WASM")

rng = np.random.default_rng(42)
x_train = rng.uniform(-2.0, 2.0, size=(24, 3))
y_train = np.sin(x_train[:, :1]) + 0.1 * x_train[:, 1:2] ** 2
enn = baux.enn_init(x_train, y_train, scale_x=True)
k_fit, k_draw = baux.split(baux.key(42), 2)
params = baux.fit(enn, k=5, key=k_fit)
post = baux.posterior(enn, np.zeros((3, 3)), params)
assert post.mu.shape == (3, 1) and post.se.shape == (3, 1)
draws, neigh = baux.sample(enn, np.zeros((2, 3)), params, key=k_draw, num_draws=4)
assert draws.shape == (2, 1, 4) and len(neigh) == 2

cat = synthetic.catalogue()
assert len(cat) == 56
assert synthetic.describe("ackley", 16)["dim"] == 16
v1 = synthetic.eval_one("ackley", np.zeros(16))
vb = synthetic.eval_batch("ackley", np.zeros((3, 16)))
assert vb.shape == (3,) and np.allclose(vb, v1)
print("OK")
"""
    proc = pyodide_session.run_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip().endswith("OK")


@pytest.mark.skipif(
    not NATIVE_INSPECT_DIR.is_dir(),
    reason="Extracted native wheel /tmp/baux_native_inspect not present",
)
def test_parity(pyodide_session: PyodideSession) -> None:
    native_code = """
import json
from baux._rust import Key, normal_hash
import numpy as np
k0 = Key(123456789)
k1, k2 = k0.split()
k3 = k0.fold(42)
arr = normal_hash(
    np.array([10, 20], dtype=np.int64), np.array([0, 1, 2], dtype=np.int64), 3
)
print(json.dumps({
    "vals": [k0.hi, k0.lo, k0.seed(), k1.hi, k1.lo, k2.hi, k2.lo, k3.hi, k3.lo],
    "normals": arr.tolist(),
}))
"""
    native_proc = subprocess.run(
        [sys.executable, "-c", native_code],
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(NATIVE_INSPECT_DIR)},
        text=True,
        capture_output=True,
        check=True,
    )
    wasm_proc = pyodide_session.run_python(native_code)
    assert wasm_proc.returncode == 0, wasm_proc.stderr
    native_out, wasm_out = json.loads(native_proc.stdout), json.loads(wasm_proc.stdout)
    assert wasm_out["vals"] == native_out["vals"]
    assert len(wasm_out["normals"]) == len(native_out["normals"])
    for row_w, row_n in zip(wasm_out["normals"], native_out["normals"], strict=True):
        assert len(row_w) == len(row_n)


def test_presets(pyodide_session: PyodideSession) -> None:
    """Every Playground preset runs in Pyodide + WASM and emits valid fig specs."""
    if not pyodide_session.has_env_json:
        pytest.skip("baux_env.json not staged when session initialized")
    presets = ml_presets()
    worker_js = (REPO_ROOT / "forest/theme/repl_worker.js").read_text(encoding="utf-8")
    boot_m = re.search(r"const BOOTSTRAP_PY\s*=\s*`(.*?)`;", worker_js, flags=re.DOTALL)
    assert boot_m, "BOOTSTRAP_PY not found in repl_worker.js"
    bootstrap_py = boot_m.group(1)
    script = f"""
import json, os
os.chdir("/home/pyodide")
globs = {{}}
exec({bootstrap_py!r}, globs, globs)
globs["_reset_namespace"]()
out = {{}}
for pid, src in {presets!r}.items():
    res = json.loads(globs["_baux_exec_script"](src, reset_ns=True))
    assert res["ok"], (
        f"{{pid}} failed: {{res.get('error')}} stderr={{res.get('stderr')}}"
    )
    assert res["stdout"].strip(), f"{{pid}} produced empty stdout"
    state = res.get("state")
    assert state is not None and state.get("fig") is not None, (
        f"{{pid}} missing fig: {{state}}"
    )
    fig = state["fig"]
    assert fig["kind"] in {{"curves", "tokamak", "field2d", "band1d"}}, fig["kind"]
    out[pid] = fig["kind"]
print("OK:" + json.dumps(out))
"""
    proc = pyodide_session.run_python(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK:" in proc.stdout
