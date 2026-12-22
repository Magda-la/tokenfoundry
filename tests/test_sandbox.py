import json
import os
import select
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tf_planner import execute_plan, plan_request
from tf_sandbox import (
    SandboxLimits,
    SandboxMemoryError,
    SandboxOutputLimitError,
    SandboxPolicyError,
    SandboxTimeoutError,
    execute_plan_isolated,
    run_bounded_subprocess,
    run_isolated_snippet,
)


class SandboxIsolationTests(unittest.TestCase):
    def test_execute_plan_isolated_matches_in_process_exact_and_forecast(self):
        prompts = [
            "What is 17.5% of £2.4m?",
            (
                "Forecast monthly sales for 1 and 3 months: "
                "2025-01=100, 2025-02=110, 2025-03=120, 2025-04=130, "
                "2025-05=140, 2025-06=150, 2025-07=160, 2025-08=170, "
                "2025-09=180, 2025-10=190"
            ),
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt[:32]):
                plan = plan_request(prompt)
                self.assertIsNotNone(plan)
                expected = execute_plan(plan)
                actual, outcome = execute_plan_isolated(
                    plan, limits=SandboxLimits(wall_seconds=5.0, max_memory_bytes=64 * 1024 * 1024)
                )
                self.assertEqual(actual, expected)
                self.assertGreaterEqual(outcome.elapsed_ms, 0)
                self.assertGreater(outcome.peak_memory_bytes, 0)

    def test_blocks_network_egress_to_real_loopback_listener(self):
        accepted = []
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen(1)
        server.settimeout(0.2)
        stop = threading.Event()

        def _accept_loop():
            while not stop.is_set():
                try:
                    ready, _, _ = select.select([server], [], [], 0.2)
                    if not ready:
                        continue
                    conn, _ = server.accept()
                    accepted.append(True)
                    conn.close()
                except OSError:
                    break

        t = threading.Thread(target=_accept_loop, daemon=True)
        t.start()
        try:
            code = (
                "import socket\n"
                "def run(payload):\n"
                "    s = socket.create_connection(('127.0.0.1', payload['port']), timeout=1)\n"
                "    s.close()\n"
                "    return {'connected': True}\n"
            )
            with self.assertRaises(SandboxPolicyError):
                run_isolated_snippet(
                    code,
                    {"port": port},
                    limits=SandboxLimits(wall_seconds=5.0),
                )
        finally:
            stop.set()
            server.close()
            t.join(timeout=1.0)
        self.assertEqual(accepted, [])

    def test_blocks_filesystem_read_and_write_and_scrubs_environment(self):
        with tempfile.TemporaryDirectory() as d:
            secret_file = Path(d) / "host_secret.txt"
            secret_file.write_text("TOP_SECRET_HOST_TOKEN", encoding="utf-8")
            escape_target = Path(d) / "escaped.txt"

            old_key = os.environ.get("TF_API_KEY")
            os.environ["TF_API_KEY"] = "x" * 40
            try:
                # 1. Host environment is scrubbed
                res, _ = run_isolated_snippet(
                    "import os\ndef run(_):\n    return {'tf_key': os.environ.get('TF_API_KEY')}\n",
                    {},
                )
                self.assertEqual(res, {"tf_key": None})

                # 2. Reading host file is blocked
                with self.assertRaises(SandboxPolicyError):
                    run_isolated_snippet(
                        "def run(p):\n    return {'data': open(p['path']).read()}\n",
                        {"path": str(secret_file)},
                    )

                # 3. Writing host file is blocked
                with self.assertRaises(SandboxPolicyError):
                    run_isolated_snippet(
                        "def run(p):\n    open(p['path'], 'w').write('pwn')\n    return {'ok': True}\n",
                        {"path": str(escape_target)},
                    )
                self.assertFalse(escape_target.exists())

                # 4. Writing even in scratch is blocked when allow_scratch_write=False
                with self.assertRaises(SandboxPolicyError):
                    run_isolated_snippet(
                        "def run(_):\n    open('local.txt', 'w').write('nope')\n    return {'ok': True}\n",
                        {},
                        limits=SandboxLimits(allow_scratch_write=False),
                    )
            finally:
                if old_key is None:
                    os.environ.pop("TF_API_KEY", None)
                else:
                    os.environ["TF_API_KEY"] = old_key

    def test_blocks_subprocess_spawn_and_ctypes(self):
        with self.assertRaises(SandboxPolicyError):
            run_isolated_snippet(
                "import subprocess\ndef run(_):\n    return {'out': subprocess.check_output(['/bin/echo', 'hi']).decode()}\n",
                {},
            )
        with self.assertRaises(SandboxPolicyError):
            run_isolated_snippet(
                "import ctypes\ndef run(_):\n    ctypes.CDLL(None)\n    return {'ok': True}\n",
                {},
            )

    def test_enforces_wall_timeout_memory_limit_and_output_cap(self):
        # 1. Wall-clock timeout
        t0 = time.monotonic()
        with self.assertRaises(SandboxTimeoutError):
            run_isolated_snippet(
                "import time\ndef run(_):\n    time.sleep(10)\n    return {}\n",
                {},
                limits=SandboxLimits(wall_seconds=0.4, cpu_seconds=2),
            )
        self.assertLess(time.monotonic() - t0, 3.0)

        # 2. Memory limit
        with self.assertRaises(SandboxMemoryError):
            run_isolated_snippet(
                "def run(_):\n    buf = bytearray(32 * 1024 * 1024)\n    return {'n': len(buf)}\n",
                {},
                limits=SandboxLimits(wall_seconds=5.0, max_memory_bytes=8 * 1024 * 1024),
            )

        # 3. Output byte cap
        with self.assertRaises(SandboxOutputLimitError):
            run_isolated_snippet(
                "def run(_):\n    return {'blob': 'A' * 10000}\n",
                {},
                limits=SandboxLimits(wall_seconds=5.0, max_output_bytes=1024),
            )

    def test_run_bounded_subprocess_enforces_clean_env_cwd_timeout_and_output(self):
        with self.assertRaises(ValueError):
            run_bounded_subprocess("relative/binary")

        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "worker.py"
            script.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys, time\n"
                "req = json.loads(sys.stdin.read())\n"
                "mode = req['mode']\n"
                "if mode == 'ok':\n"
                "    print(json.dumps({'cwd': os.getcwd(), 'has_secret': 'TF_API_KEY' in os.environ}))\n"
                "elif mode == 'flood':\n"
                "    sys.stdout.write('X' * 20000)\n"
                "    sys.stdout.flush()\n"
                "elif mode == 'sleep':\n"
                "    time.sleep(10)\n",
                encoding="utf-8",
            )
            script.chmod(script.stat().st_mode | stat.S_IXUSR)

            old_key = os.environ.get("TF_API_KEY")
            os.environ["TF_API_KEY"] = "s" * 40
            try:
                outcome = run_bounded_subprocess(
                    str(script),
                    stdin_bytes=json.dumps({"mode": "ok"}).encode(),
                    limits=SandboxLimits(wall_seconds=5.0, max_output_bytes=4096),
                )
                parsed = json.loads(outcome.stdout.decode())
                self.assertFalse(parsed["has_secret"])
                self.assertNotEqual(os.path.realpath(parsed["cwd"]), os.path.realpath(os.getcwd()))
                # Disposable scratch cwd must be cleaned up after exit
                self.assertFalse(os.path.exists(parsed["cwd"]))

                with self.assertRaises(SandboxOutputLimitError):
                    run_bounded_subprocess(
                        str(script),
                        stdin_bytes=json.dumps({"mode": "flood"}).encode(),
                        limits=SandboxLimits(wall_seconds=5.0, max_output_bytes=512),
                    )

                t0 = time.monotonic()
                with self.assertRaises(SandboxTimeoutError):
                    run_bounded_subprocess(
                        str(script),
                        stdin_bytes=json.dumps({"mode": "sleep"}).encode(),
                        limits=SandboxLimits(wall_seconds=0.4, cpu_seconds=2),
                    )
                self.assertLess(time.monotonic() - t0, 3.0)
            finally:
                if old_key is None:
                    os.environ.pop("TF_API_KEY", None)
                else:
                    os.environ["TF_API_KEY"] = old_key

    def test_blocks_low_level_os_open_os_system_and_scratch_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d) / "secret.txt"
            secret.write_text("hidden", encoding="utf-8")

            # os.open on host file is blocked even though os is importable
            with self.assertRaises(SandboxPolicyError):
                run_isolated_snippet(
                    "import os\ndef run(p):\n    fd = os.open(p['path'], os.O_RDONLY)\n    os.close(fd)\n    return {}\n",
                    {"path": str(secret)},
                )

            # os.system is blocked
            with self.assertRaises(SandboxPolicyError):
                run_isolated_snippet(
                    "import os\ndef run(_):\n    os.system('/bin/echo pwn')\n    return {}\n",
                    {},
                )

            # With allow_scratch_write=True, local scratch works, ../ traversal fails, >max_file_bytes fails
            limits = SandboxLimits(allow_scratch_write=True, max_file_bytes=256)
            res, _ = run_isolated_snippet(
                "def run(_):\n    with open('ok.txt', 'w') as f:\n        f.write('hello')\n    return {'read': open('ok.txt').read()}\n",
                {},
                limits=limits,
            )
            self.assertEqual(res, {"read": "hello"})

            with self.assertRaises(SandboxPolicyError):
                run_isolated_snippet(
                    "def run(_):\n    open('../escape.txt', 'w').write('bad')\n    return {}\n",
                    {},
                    limits=limits,
                )

    def test_sandbox_limits_rejects_booleans_nans_and_inconsistent_write_policy(self):
        bad_kwargs = [
            {"wall_seconds": True},
            {"wall_seconds": float("nan")},
            {"wall_seconds": 0.01},
            {"cpu_seconds": True},
            {"cpu_seconds": 0},
            {"max_memory_bytes": 1024},
            {"max_output_bytes": 10},
            {"max_open_files": 4},
            {"allow_scratch_write": False, "max_file_bytes": 1024},
            {"allow_scratch_write": "yes"},
        ]
        for kw in bad_kwargs:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                SandboxLimits(**kw)


if __name__ == "__main__":
    unittest.main()
