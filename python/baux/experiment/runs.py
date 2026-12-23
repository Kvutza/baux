"""CLI entrypoint for browsing the shared baux run catalogue."""

from __future__ import annotations

import os
import subprocess
import sys

from .runner import _findrunner, _reporoot


def main(argv: list[str] | None = None) -> int:
    """Forward CLI arguments directly to `baux-runner history`."""
    root = _reporoot()
    runner = _findrunner(root)
    args = sys.argv[1:] if argv is None else list(argv)
    env = os.environ.copy()
    env.setdefault("BUILD_WORKSPACE_DIRECTORY", str(root))
    proc = subprocess.run(
        [str(runner), "history", *args],
        cwd=root,
        env=env,
        check=False,
    )
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
