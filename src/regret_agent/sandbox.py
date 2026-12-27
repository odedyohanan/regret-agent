"""Static checks and process isolation for generated code."""

from __future__ import annotations

import ast
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path

from .log import without_home

MODEL_IMPORTS = {"numpy", "scipy", "math"}
EXTRACT_IMPORTS = MODEL_IMPORTS | {"pandas", "json", "re", "io", "csv", "datetime", "bs4", "xml", "openpyxl"}
BANNED_NAMES = {
    "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "breakpoint", "input",
}  # fmt: skip
# Agents wait cheaply, but the documents they fetch are parsed on this machine. One limit for all of them, however many run.
MAX_PROCESSES = 3
NICENESS = 10  # below the user's own programs, which then stay responsive
_slots = threading.BoundedSemaphore(MAX_PROCESSES)
# Structural and unit constants. Anything else is a modelling choice and must be a declared parameter.
UNIT_LITERALS = {0, 1, 2, 3, 4, 7, 10, 12, 24, 52, 60, 100, 365, 365.25, 1000, 1_000_000, 1_000_000_000, 0.5}


class CodeRejected(Exception):
    pass


class SandboxError(Exception):
    """Generated code failed at run time. The message is the tail of its stderr."""


class SandboxUnavailable(Exception):
    pass


def check_code(code: str, allowed: set[str], required: set[str], literals: bool = False) -> None:
    """Raise CodeRejected listing every problem. Isolation is the sandbox's job; this gives early, clear feedback."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise CodeRejected(f"syntax error on line {exc.lineno}: {exc.msg}") from None
    problems = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or "."]
            problems += [f"line {line}: import of {n} is not allowed" for n in names if n.split(".")[0] not in allowed]
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"line {line}: {node.id} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"line {line}: access to {node.attr} is not allowed")
        elif literals and isinstance(node, ast.Constant) and type(node.value) in (int, float):
            tiny = 0 < abs(node.value) <= 1e-6
            if node.value not in UNIT_LITERALS and not tiny:
                problems.append(
                    f"line {line}: undeclared number {node.value}; make it a parameter so its origin is recorded"
                )
        elif literals and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("float", "int") and node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str):
                    problems.append(f"line {line}: number hidden in a string")
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    problems += [f"missing function {name}()" for name in sorted(required - defined)]
    if problems:
        raise CodeRejected("; ".join(problems))


def _python_roots() -> list[str]:
    roots = {sys.prefix, sys.base_prefix, sysconfig.get_paths()["purelib"], os.path.dirname(sys.executable)}
    roots |= {os.path.realpath(r) for r in roots} | {os.path.dirname(os.path.realpath(sys.executable))}
    return sorted(roots)


def _seatbelt(workdir: Path) -> str:
    def subpaths(paths):
        return " ".join(f'(subpath "{p}")' for p in paths)

    return f"""(version 1)
(deny default)
(allow process-exec) (allow process-fork) (allow sysctl-read)
(allow file-read-metadata)
(allow file-read* (literal "/"))
(allow file-read* {
        subpaths(
            [
                *_python_roots(),
                "/usr",
                "/System",
                "/Library",
                "/dev",
                "/private/etc",
                "/private/var/db/dyld",
                "/opt/homebrew",
                str(workdir),
            ]
        )
    })
(allow file-write* (subpath "{workdir}") (literal "/dev/null"))
"""


def _wrap(command: list[str], workdir: Path, unsafe: bool) -> list[str]:
    if unsafe:
        return command
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return ["sandbox-exec", "-p", _seatbelt(workdir), *command]
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for root in ["/usr", "/lib", "/lib64", "/bin", "/etc", *_python_roots()]:
            if os.path.exists(root):
                args += ["--ro-bind", root, root]
        return [*args, "--bind", str(workdir), str(workdir), *command]
    raise SandboxUnavailable("no sandbox-exec or bwrap found; pass --unsafe-no-sandbox to run without isolation")


def run_python(script: str, args: list[str], workdir: Path, timeout: int, unsafe: bool = False) -> str:
    """Run workdir/script. Only workdir is writable, and there is no network. Waits for a free slot, untimed."""
    workdir = workdir.resolve()

    def limits():
        import resource

        os.nice(NICENESS)
        resource.setrlimit(resource.RLIMIT_CPU, (timeout * 4, timeout * 4))
        resource.setrlimit(resource.RLIMIT_FSIZE, (500_000_000, 500_000_000))

    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(workdir), "TMPDIR": str(workdir), "LANG": "en_US.UTF-8",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }  # fmt: skip
    command = _wrap([sys.executable, "-I", str(workdir / script), *args], workdir, unsafe)
    with _slots:
        process = subprocess.Popen(
            command, cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=limits,
            start_new_session=True,
        )  # fmt: skip
        try:
            out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)  # with any processes it started
            process.communicate()
            raise SandboxError(f"timed out after {timeout}s") from None
    if process.returncode:
        raise SandboxError(without_home(err or f"exit code {process.returncode}")[-2500:])
    return out
