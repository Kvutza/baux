"""Sandboxed subprocess evaluator for generated Python code."""

import ast
import contextlib
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
request = json.load(sys.stdin)
report = dict(
    syntax=False,
    interface=False,
    passed=0,
    total=len(request["inputs"]),
    cases=[],
    status="syntax_error",
)
try:
    tree = ast.parse(request["source"], filename="<generated>")
    program = compile(tree, "<generated>", "exec")
    report["syntax"] = True
    report["interface"] = any(
        isinstance(n, ast.FunctionDef) and n.name == request["entrypoint"]
        for n in tree.body
    )
    if request["execute"]:
        namespace = {}
        with (
            open("/dev/null", "w") as sink,
            contextlib.redirect_stdout(sink),
            contextlib.redirect_stderr(sink),
        ):
            exec(program, namespace)  # noqa: S102
            function = namespace.get(request["entrypoint"])
            report["interface"] = callable(function)
            for index, args in enumerate(request["inputs"]):
                try:
                    actual = function(*args)
                    json.dumps(actual, allow_nan=False)
                    report["cases"].append(dict(index=index, actual=actual))
                except BaseException as error:  # noqa: BLE001
                    report["cases"].append(
                        dict(index=index, passed=False, error=type(error).__name__)
                    )
    report["status"] = "evaluated"
except BaseException as error:  # noqa: BLE001
    report["error"] = type(error).__name__
json.dump(report, sys.stdout)
