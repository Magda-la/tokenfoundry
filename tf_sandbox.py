"""Execution isolation for Core workflows and local subprocesses.

Enforces bounded wall time, CPU time, memory, output size, open files, file size,
clean environment, disposable scratch directories, and (for isolated Python workers)
network, host filesystem, subprocess and ctypes lockdown via sys.addaudithook.

Thread-safe: avoids multi-threaded unsafe preexec_fn by applying POSIX rlimits
inside a fresh isolated child process before exec/execution.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tf_planner import ExecutionResult, ValidatedPlan

CORE_DIR = str(Path(__file__).resolve().parent)

MIN_WALL_SECONDS = 0.1
MAX_WALL_SECONDS = 60.0
MIN_CPU_SECONDS = 1
MAX_CPU_SECONDS = 60
MIN_MEMORY_BYTES = 4 * 1024 * 1024
MAX_MEMORY_BYTES = 512 * 1024 * 1024
MIN_OUTPUT_BYTES = 256
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024
MIN_OPEN_FILES = 16
MAX_OPEN_FILES = 256


class SandboxError(RuntimeError):
    """Base error for bounded execution failures."""


class SandboxTimeoutError(SandboxError):
    """Raised when an isolated process exceeds its wall-clock or CPU limit."""


class SandboxMemoryError(SandboxError):
    """Raised when an isolated worker exceeds its memory limit."""


class SandboxOutputLimitError(SandboxError):
    """Raised when an isolated process exceeds its stdout/stderr byte cap."""


class SandboxPolicyError(SandboxError):
    """Raised when an isolated worker attempts a blocked network, fs or process action."""


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_strict_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class SandboxLimits:
    wall_seconds: float = 10.0
    cpu_seconds: int = 5
    max_memory_bytes: int = 128 * 1024 * 1024
    max_output_bytes: int = 65536
    max_file_bytes: int = 0
    max_open_files: int = 64
    allow_scratch_write: bool = False

    def __post_init__(self) -> None:
        if not _is_strict_number(self.wall_seconds) or not (
            MIN_WALL_SECONDS <= float(self.wall_seconds) <= MAX_WALL_SECONDS
        ):
            raise ValueError(
                f"wall_seconds must be between {MIN_WALL_SECONDS} and {MAX_WALL_SECONDS}"
            )
        if not _is_strict_int(self.cpu_seconds) or not (
            MIN_CPU_SECONDS <= self.cpu_seconds <= MAX_CPU_SECONDS
        ):
            raise ValueError(
                f"cpu_seconds must be an integer between {MIN_CPU_SECONDS} and {MAX_CPU_SECONDS}"
            )
        if not _is_strict_int(self.max_memory_bytes) or not (
            MIN_MEMORY_BYTES <= self.max_memory_bytes <= MAX_MEMORY_BYTES
        ):
            raise ValueError(
                f"max_memory_bytes must be between {MIN_MEMORY_BYTES} and {MAX_MEMORY_BYTES}"
            )
        if not _is_strict_int(self.max_output_bytes) or not (
            MIN_OUTPUT_BYTES <= self.max_output_bytes <= MAX_OUTPUT_BYTES
        ):
            raise ValueError(
                f"max_output_bytes must be between {MIN_OUTPUT_BYTES} and {MAX_OUTPUT_BYTES}"
            )
        if not _is_strict_int(self.max_file_bytes) or not (
            0 <= self.max_file_bytes <= MAX_FILE_BYTES
        ):
            raise ValueError(
                f"max_file_bytes must be between 0 and {MAX_FILE_BYTES}"
            )
        if not _is_strict_int(self.max_open_files) or not (
            MIN_OPEN_FILES <= self.max_open_files <= MAX_OPEN_FILES
        ):
            raise ValueError(
                f"max_open_files must be between {MIN_OPEN_FILES} and {MAX_OPEN_FILES}"
            )
        if type(self.allow_scratch_write) is not bool:
            raise ValueError("allow_scratch_write must be a boolean")
        if not self.allow_scratch_write and self.max_file_bytes > 0:
            raise ValueError(
                "max_file_bytes must be 0 when allow_scratch_write is False"
            )


@dataclass(frozen=True)
class SandboxOutcome:
    stdout: bytes
    elapsed_ms: int
    peak_memory_bytes: int = 0


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _run_process_bounded(
    cmd: list[str],
    *,
    stdin_bytes: bytes,
    limits: SandboxLimits,
    env: dict[str, str],
) -> tuple[int, bytes, bytes, int]:
    """Run a child process in a disposable 0700 scratch cwd with hard time and byte caps."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tf-sandbox-") as scratch:
        os.chmod(scratch, 0o700)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=scratch,
            env=env,
            start_new_session=True,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        overflow = threading.Event()
        cap = limits.max_output_bytes

        def _read_bounded(stream, sink: list[bytes], limit: int) -> None:
            total = 0
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        overflow.set()
                        _kill_process_group(proc.pid)
                        break
                    sink.append(chunk)
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        def _write_stdin() -> None:
            try:
                if stdin_bytes:
                    proc.stdin.write(stdin_bytes)
                proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        t_out = threading.Thread(
            target=_read_bounded, args=(proc.stdout, stdout_chunks, cap), daemon=True
        )
        t_err = threading.Thread(
            target=_read_bounded, args=(proc.stderr, stderr_chunks, cap), daemon=True
        )
        t_in = threading.Thread(target=_write_stdin, daemon=True)
        t_out.start()
        t_err.start()
        t_in.start()

        timed_out = False
        try:
            proc.wait(timeout=float(limits.wall_seconds))
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group(proc.pid)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        finally:
            t_in.join(timeout=1.0)
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            # Ensure no surviving grandchild in the process group
            _kill_process_group(proc.pid)

        elapsed_ms = int((time.monotonic() - start) * 1000)
        if overflow.is_set():
            raise SandboxOutputLimitError("Sandbox output exceeded byte limit")
        if timed_out:
            raise SandboxTimeoutError("Sandbox execution exceeded wall-clock limit")
        return (
            proc.returncode if proc.returncode is not None else -1,
            b"".join(stdout_chunks),
            b"".join(stderr_chunks),
            elapsed_ms,
        )


_EXEC_SHIM = r"""
import json, os, resource, sys

def _set_limit(name, soft, hard):
    res = getattr(resource, name, None)
    if res is None:
        return
    try:
        cur_soft, cur_hard = resource.getrlimit(res)
        if cur_hard != resource.RLIM_INFINITY:
            hard = min(hard, cur_hard)
            soft = min(soft, hard)
        resource.setrlimit(res, (soft, hard))
    except (ValueError, OSError):
        pass

cfg = json.loads(sys.argv[1])
_set_limit("RLIMIT_CORE", 0, 0)
_set_limit("RLIMIT_CPU", cfg["cpu"], cfg["cpu"])
_set_limit("RLIMIT_FSIZE", cfg["fsize"], cfg["fsize"])
_set_limit("RLIMIT_NOFILE", cfg["nofile"], cfg["nofile"])
if sys.platform.startswith("linux"):
    as_limit = max(cfg["mem"] + 96 * 1024 * 1024, 192 * 1024 * 1024)
    _set_limit("RLIMIT_AS", as_limit, as_limit)
binary = cfg["binary"]
argv = [binary, *cfg["args"]]
os.execve(binary, argv, cfg["env"])
"""


def run_bounded_subprocess(
    binary: str,
    args: Sequence[str] = (),
    *,
    stdin_bytes: bytes = b"",
    limits: SandboxLimits = SandboxLimits(),
    allowed_env: Mapping[str, str] | None = None,
) -> SandboxOutcome:
    """Execute an absolute local binary with stripped env, scratch cwd, rlimits and caps."""
    if not isinstance(binary, str) or not os.path.isabs(binary):
        raise ValueError("Subprocess binary must be an absolute path")
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        raise ValueError("Subprocess binary must be an executable file")
    if not isinstance(limits, SandboxLimits):
        raise TypeError("limits must be a SandboxLimits instance")
    if not isinstance(stdin_bytes, bytes):
        raise TypeError("stdin_bytes must be bytes")
    arg_list = []
    for a in args:
        if not isinstance(a, str):
            raise TypeError("Subprocess arguments must be strings")
        arg_list.append(a)

    clean_env: dict[str, str] = {}
    if allowed_env is not None:
        for k, v in allowed_env.items():
            if not isinstance(k, str) or not isinstance(v, str) or not k:
                raise ValueError("allowed_env keys and values must be strings")
            clean_env[k] = v

    shim_cfg = {
        "binary": binary,
        "args": arg_list,
        "env": clean_env,
        "cpu": limits.cpu_seconds,
        "fsize": limits.max_file_bytes,
        "nofile": limits.max_open_files,
        "mem": limits.max_memory_bytes,
    }
    rc, stdout, _stderr, elapsed_ms = _run_process_bounded(
        [sys.executable, "-I", "-B", "-c", _EXEC_SHIM, json.dumps(shim_cfg)],
        stdin_bytes=stdin_bytes,
        limits=limits,
        env={},
    )
    if rc == -signal.SIGXCPU or rc == 128 + getattr(signal, "SIGXCPU", 24):
        raise SandboxTimeoutError("Sandbox execution exceeded CPU limit")
    if rc in (-signal.SIGKILL, 137):
        raise SandboxMemoryError("Sandbox subprocess was terminated by resource limit")
    if rc != 0:
        raise SandboxError(f"Bounded subprocess exited with status {rc}")
    return SandboxOutcome(stdout=stdout, elapsed_ms=elapsed_ms, peak_memory_bytes=0)


_ISOLATED_WORKER_CODE = r"""
import json
import os
import resource
import sys
import threading
import time
import tracemalloc

BLOCKED_PREFIXES = (
    "socket.",
    "urllib.",
    "http.client.",
    "ftplib.",
    "smtplib.",
    "imaplib.",
    "poplib.",
    "webbrowser.",
    "subprocess.",
    "ctypes.",
    "shutil.",
    "tempfile.",
    "fcntl.",
    "pty.",
    "glob.",
)
BLOCKED_EXACT = frozenset(
    {
        "os.system",
        "os.exec",
        "os.spawn",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.kill",
        "os.killpg",
        "os.listdir",
        "os.scandir",
        "os.mkdir",
        "os.makedirs",
        "os.remove",
        "os.unlink",
        "os.rename",
        "os.replace",
        "os.rmdir",
        "os.chmod",
        "os.chown",
        "os.chflags",
        "os.link",
        "os.symlink",
        "os.truncate",
        "os.utime",
        "os.chdir",
        "os.putenv",
        "os.unsetenv",
        "sys.addaudithook",
        "import",
    }
)


def _set_limit(name, soft, hard):
    res = getattr(resource, name, None)
    if res is None:
        return
    try:
        cur_soft, cur_hard = resource.getrlimit(res)
        if cur_hard != resource.RLIM_INFINITY:
            hard = min(hard, cur_hard)
            soft = min(soft, hard)
        resource.setrlimit(res, (soft, hard))
    except (ValueError, OSError):
        pass


def _arm_sandbox(cfg, scratch_real, *, lock_code_exec=True):
    _set_limit("RLIMIT_CORE", 0, 0)
    _set_limit("RLIMIT_CPU", cfg["cpu"], cfg["cpu"])
    _set_limit("RLIMIT_FSIZE", cfg["fsize"], cfg["fsize"])
    _set_limit("RLIMIT_NOFILE", cfg["nofile"], cfg["nofile"])
    if sys.platform.startswith("linux"):
        as_limit = max(cfg["mem"] + 96 * 1024 * 1024, 192 * 1024 * 1024)
        _set_limit("RLIMIT_AS", as_limit, as_limit)

    allow_scratch_write = bool(cfg["allow_scratch_write"])
    allowed_imports = frozenset({"math", "decimal", "datetime", "json", "re", "time", "os", "sys"})

    def _audit(event, args):
        if event in ("compile", "exec") and lock_code_exec:
            raise PermissionError(f"Blocked code execution event: {event}")
        if event == "import":
            mod = args[0] if args else ""
            if lock_code_exec or mod not in allowed_imports:
                raise PermissionError(f"Blocked import: {mod}")
            return
        if event == "open":
            if not allow_scratch_write:
                raise PermissionError("Filesystem access blocked in sandbox")
            path = args[0] if args else None
            if not isinstance(path, (str, bytes, os.PathLike)):
                raise PermissionError("Descriptor open blocked in sandbox")
            target = os.path.realpath(os.fsdecode(path))
            if not (target == scratch_real or target.startswith(scratch_real + os.sep)):
                raise PermissionError("Filesystem path outside sandbox scratch")
            return
        if event in BLOCKED_EXACT or any(event.startswith(p) for p in BLOCKED_PREFIXES):
            raise PermissionError(f"Blocked sandbox event: {event}")

    sys.addaudithook(_audit)


def _main():
    raw = sys.stdin.read()
    req = json.loads(raw)
    cfg = req["limits"]
    mode = req["mode"]
    scratch_real = os.path.realpath(os.getcwd())

    # Pre-import approved plan engine before locking filesystem/imports
    plan_fn = None
    plan_cls = None
    dec_cls = None
    if mode == "plan":
        from decimal import Decimal
        sys.path.insert(0, req["core_dir"])
        import tf_planner
        plan_fn = tf_planner.execute_plan
        plan_cls = tf_planner.ValidatedPlan
        dec_cls = Decimal

    tracemalloc.start(1)
    baseline, _ = tracemalloc.get_traced_memory()
    max_mem = int(cfg["mem"])
    stop_watch = threading.Event()

    def _watchdog():
        while not stop_watch.is_set():
            cur, _ = tracemalloc.get_traced_memory()
            if cur - baseline > max_mem:
                os._exit(137)
            time.sleep(0.01)

    watcher = threading.Thread(target=_watchdog, daemon=True)
    watcher.start()

    try:
        if mode == "plan":
            _arm_sandbox(cfg, scratch_real, lock_code_exec=True)
            p = req["plan"]
            plan = plan_cls(
                intent=p["intent"],
                source=p["source"],
                operation=p["operation"],
                label=p["label"],
                cadence=p["cadence"],
                horizons=tuple(p["horizons"]),
                observations=tuple(dec_cls(x) for x in p["observations"]),
                period_labels=tuple(p["period_labels"]),
                unit_prefix=p["unit_prefix"],
                pct=dec_cls(p["pct"]) if p["pct"] is not None else None,
                base=dec_cls(p["base"]) if p["base"] is not None else None,
                scale=p["scale"],
                strategy_id=p.get("strategy_id"),
                strategy_version=p.get("strategy_version"),
                candidate_methods=tuple(p.get("candidate_methods") or ()),
                strategy_params=tuple(
                    (k, v) for k, v in (p.get("strategy_params") or [])
                ),
            )
            res = plan_fn(plan)
            result = {
                "text": res.text,
                "selected_models": list(res.selected_models),
                "target_periods": list(res.target_periods),
            }
        elif mode == "snippet":
            _arm_sandbox(cfg, scratch_real, lock_code_exec=False)
            ns = {"__builtins__": __builtins__}
            exec(compile(req["code"], "<sandbox>", "exec"), ns, ns)
            fn = ns.get("run")
            if not callable(fn):
                raise RuntimeError("Snippet must define callable run(payload)")
            result = fn(req["payload"])
        else:
            raise RuntimeError("Unsupported sandbox mode")

        _, peak = tracemalloc.get_traced_memory()
        peak_delta = max(1, peak - baseline)
        if peak_delta > max_mem:
            out = {"status": "memory_error", "peak_memory_bytes": peak_delta}
        else:
            out = {"status": "ok", "result": result, "peak_memory_bytes": peak_delta}
    except PermissionError as exc:
        _, peak = tracemalloc.get_traced_memory()
        out = {
            "status": "policy_error",
            "reason": str(exc)[:160],
            "peak_memory_bytes": max(0, peak - baseline),
        }
    except MemoryError:
        _, peak = tracemalloc.get_traced_memory()
        out = {"status": "memory_error", "peak_memory_bytes": max(0, peak - baseline)}
    except Exception as exc:
        _, peak = tracemalloc.get_traced_memory()
        out = {
            "status": "error",
            "reason": type(exc).__name__,
            "peak_memory_bytes": max(0, peak - baseline),
        }
    finally:
        stop_watch.set()

    sys.stdout.write(json.dumps(out, separators=(",", ":")))
    sys.stdout.flush()


_main()
"""


def _invoke_isolated_worker(
    request_obj: dict[str, Any], limits: SandboxLimits
) -> tuple[Any, SandboxOutcome]:
    if not isinstance(limits, SandboxLimits):
        raise TypeError("limits must be a SandboxLimits instance")
    envelope = dict(
        request_obj,
        limits={
            "cpu": limits.cpu_seconds,
            "fsize": limits.max_file_bytes,
            "nofile": limits.max_open_files,
            "mem": limits.max_memory_bytes,
            "allow_scratch_write": limits.allow_scratch_write,
        },
    )
    rc, stdout, _stderr, elapsed_ms = _run_process_bounded(
        [sys.executable, "-I", "-B", "-c", _ISOLATED_WORKER_CODE],
        stdin_bytes=json.dumps(envelope, separators=(",", ":")).encode("utf-8"),
        limits=limits,
        env={},
    )
    if rc == -signal.SIGXCPU or rc == 128 + getattr(signal, "SIGXCPU", 24):
        raise SandboxTimeoutError("Sandbox execution exceeded CPU limit")
    if rc in (-signal.SIGKILL, 137):
        raise SandboxMemoryError("Sandbox worker exceeded memory limit")
    if rc != 0 or not stdout:
        raise SandboxError("Isolated worker exited abnormally")
    try:
        parsed = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SandboxError("Isolated worker returned malformed output") from None

    status = parsed.get("status")
    peak_mem = int(parsed.get("peak_memory_bytes", 0) or 0)
    if status == "ok":
        return (
            parsed["result"],
            SandboxOutcome(
                stdout=stdout,
                elapsed_ms=elapsed_ms,
                peak_memory_bytes=peak_mem,
            ),
        )
    if status == "policy_error":
        raise SandboxPolicyError(parsed.get("reason") or "Sandbox policy violation")
    if status == "memory_error":
        raise SandboxMemoryError("Sandbox worker exceeded memory limit")
    raise SandboxError(f"Sandbox worker error: {parsed.get('reason', 'unknown')}")


def _serialize_plan(plan: ValidatedPlan) -> dict[str, Any]:
    if not isinstance(plan, ValidatedPlan):
        raise TypeError("plan must be a ValidatedPlan")
    return {
        "intent": plan.intent,
        "source": plan.source,
        "operation": plan.operation,
        "label": plan.label,
        "cadence": plan.cadence,
        "horizons": list(plan.horizons),
        "observations": [str(x) for x in plan.observations],
        "period_labels": list(plan.period_labels),
        "unit_prefix": plan.unit_prefix,
        "pct": str(plan.pct) if plan.pct is not None else None,
        "base": str(plan.base) if plan.base is not None else None,
        "scale": plan.scale,
        "strategy_id": plan.strategy_id,
        "strategy_version": plan.strategy_version,
        "candidate_methods": list(plan.candidate_methods),
        "strategy_params": [[k, v] for k, v in plan.strategy_params],
    }


def execute_plan_isolated(
    plan: ValidatedPlan,
    *,
    limits: SandboxLimits = SandboxLimits(),
) -> tuple[ExecutionResult, SandboxOutcome]:
    """Run tf_planner.execute_plan in an isolated, networkless, secret-free worker."""
    raw_res, outcome = _invoke_isolated_worker(
        {"mode": "plan", "core_dir": CORE_DIR, "plan": _serialize_plan(plan)},
        limits,
    )
    if not isinstance(raw_res, dict) or not isinstance(raw_res.get("text"), str):
        raise SandboxError("Isolated plan worker returned invalid result")
    return (
        ExecutionResult(
            text=raw_res["text"],
            selected_models=tuple(raw_res.get("selected_models") or ()),
            target_periods=tuple(raw_res.get("target_periods") or ()),
        ),
        outcome,
    )


def run_isolated_snippet(
    code: str,
    payload: Any,
    *,
    limits: SandboxLimits = SandboxLimits(),
) -> tuple[Any, SandboxOutcome]:
    """Host-only governed helper to exercise sandbox isolation controls on a bounded snippet.

    Never expose this function directly to untrusted HTTP prompts or model output.
    """
    if not isinstance(code, str) or not code.strip() or len(code) > 8192:
        raise ValueError("code must be a non-empty string up to 8192 characters")
    return _invoke_isolated_worker(
        {"mode": "snippet", "code": code, "payload": payload},
        limits,
    )
