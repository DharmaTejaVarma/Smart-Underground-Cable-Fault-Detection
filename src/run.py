"""Unified full-stack server launcher starting FastAPI backend and Streamlit frontend together."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import ctypes
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any

import requests

# Ensure project root is importable when invoked as `python src/run.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import AppSettings, get_settings  # noqa: E402
from src.core.logging import get_logger, setup_logging  # noqa: E402

logger = get_logger("src.run")


class _WindowsJobGuard:
    """Bind spawned child servers to a Windows Job Object killed automatically on exit."""

    def __init__(self) -> None:
        self._kernel32: Any = None
        self._job_handle: int | None = None
        if os.name != "nt":
            return

        import ctypes.wintypes as wt

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_uint64)
                for name in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", wt.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wt.LARGE_INTEGER),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD),
            ]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return
        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(job)
            return
        self._kernel32 = kernel32
        self._job_handle = int(job)

    def assign(self, proc: subprocess.Popen[Any]) -> None:
        """Assign a running child process to the Windows Job Object if active."""
        if self._kernel32 is None or self._job_handle is None or proc.poll() is not None:
            return
        proc_handle = self._kernel32.OpenProcess(0x1F0FFF, False, proc.pid)
        if not proc_handle:
            return
        try:
            self._kernel32.AssignProcessToJobObject(self._job_handle, proc_handle)
        finally:
            self._kernel32.CloseHandle(proc_handle)

    def close(self) -> None:
        """Release the job handle, terminating any remaining child processes."""
        if self._kernel32 is not None and self._job_handle is not None:
            self._kernel32.CloseHandle(self._job_handle)
            self._job_handle = None


def connect_host_for(bind_host: str) -> str:
    """Return a client-connectable host corresponding to a server bind address."""
    normalized = bind_host.strip()
    if normalized in {"0.0.0.0", "::", ""}:
        return "127.0.0.1"
    return normalized


def build_child_env(
    api_host: str,
    api_port: int,
    ui_port: int,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment variables synchronizing frontend and backend URLs."""
    env = dict(os.environ if base_env is None else base_env)
    api_base_url = f"http://{connect_host_for(api_host)}:{api_port}"
    env["API_HOST"] = api_host
    env["API_PORT"] = str(api_port)
    env["API_BASE_URL"] = api_base_url
    env["STREAMLIT_SERVER_PORT"] = str(ui_port)

    root_str = str(PROJECT_ROOT)
    existing_pythonpath = env.get("PYTHONPATH", "").strip()
    if existing_pythonpath:
        parts = existing_pythonpath.split(os.pathsep)
        if root_str not in parts:
            env["PYTHONPATH"] = os.pathsep.join([root_str, existing_pythonpath])
    else:
        env["PYTHONPATH"] = root_str
    return env


def build_server_commands(
    python_exe: str,
    api_host: str,
    api_port: int,
    ui_port: int,
    *,
    reload: bool = False,
    headless: bool = False,
) -> tuple[list[str], list[str]]:
    """Construct uvicorn backend and streamlit frontend CLI commands."""
    backend_cmd = [
        python_exe,
        "-m",
        "uvicorn",
        "src.api.main:app",
        "--host",
        api_host,
        "--port",
        str(api_port),
    ]
    if reload:
        backend_cmd.append("--reload")

    frontend_cmd = [
        python_exe,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_ROOT / "src" / "ui" / "app.py"),
        "--server.port",
        str(ui_port),
    ]
    if headless:
        frontend_cmd.extend(["--server.headless", "true"])
    return backend_cmd, frontend_cmd


def is_port_in_use(host: str, port: int) -> bool:
    """Return True if a TCP port on the target host is already accepting connections."""
    target_host = connect_host_for(host)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((target_host, port)) == 0


def wait_for_backend_ready(
    backend_proc: subprocess.Popen[Any],
    ready_url: str,
    *,
    timeout_sec: float = 45.0,
    poll_interval_sec: float = 0.25,
) -> None:
    """Block until the FastAPI /health/ready endpoint returns 200 or the process fails."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        rc = backend_proc.poll()
        if rc is not None:
            raise RuntimeError(f"FastAPI backend exited prematurely with exit code {rc}.")
        try:
            response = requests.get(ready_url, timeout=1.5)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(poll_interval_sec)

    raise TimeoutError(f"Timed out waiting for FastAPI backend readiness at {ready_url} after {timeout_sec:.1f}s.")


def terminate_process(
    proc: subprocess.Popen[Any] | None,
    *,
    name: str,
    timeout_sec: float = 8.0,
) -> None:
    """Terminate a child process gracefully, escalating to kill on timeout."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        logger.warning("%s did not exit within %.1fs; forcing kill.", name, timeout_sec)
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    except OSError as exc:
        logger.warning("Error stopping %s: %s", name, exc)


def parse_args(argv: Sequence[str] | None = None, settings: AppSettings | None = None) -> argparse.Namespace:
    """Parse CLI options for launching backend and frontend servers together."""
    cfg = settings or get_settings()
    default_ui_port = int(os.environ.get("STREAMLIT_SERVER_PORT", "8501"))
    parser = argparse.ArgumentParser(
        prog="python run.py",
        description="Run the FastAPI backend and Streamlit frontend together with a single command.",
    )
    parser.add_argument("--api-host", default=cfg.api.host, help=f"FastAPI bind host (default: {cfg.api.host})")
    parser.add_argument("--api-port", type=int, default=cfg.api.port, help=f"FastAPI port (default: {cfg.api.port})")
    parser.add_argument("--ui-port", type=int, default=default_ui_port, help=f"Streamlit port (default: {default_ui_port})")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for backend development")
    parser.add_argument("--headless", action="store_true", help="Run Streamlit in headless mode without opening a browser")
    parser.add_argument(
        "--ready-timeout",
        type=float,
        default=45.0,
        help="Seconds to wait for FastAPI /health/ready before starting Streamlit (default: 45.0)",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def run_fullstack(
    *,
    api_host: str,
    api_port: int,
    ui_port: int,
    reload: bool = False,
    headless: bool = False,
    ready_timeout: float = 45.0,
) -> int:
    """Start FastAPI, wait for readiness, then launch and supervise Streamlit."""
    if api_port == ui_port:
        print(f"Error: --api-port and --ui-port must be different (both set to {api_port}).", file=sys.stderr)
        return 2

    if is_port_in_use(api_host, api_port):
        print(
            f"Error: Backend port {api_port} is already in use on {connect_host_for(api_host)}. "
            "Stop the existing process or pass --api-port <PORT>.",
            file=sys.stderr,
        )
        return 1

    if is_port_in_use("127.0.0.1", ui_port):
        print(
            f"Error: Frontend port {ui_port} is already in use on 127.0.0.1. "
            "Stop the existing process or pass --ui-port <PORT>.",
            file=sys.stderr,
        )
        return 1

    connect_host = connect_host_for(api_host)
    ready_url = f"http://{connect_host}:{api_port}/health/ready"
    ui_url = f"http://localhost:{ui_port}"
    child_env = build_child_env(api_host=api_host, api_port=api_port, ui_port=ui_port)
    backend_cmd, frontend_cmd = build_server_commands(
        sys.executable,
        api_host,
        api_port,
        ui_port,
        reload=reload,
        headless=headless,
    )

    backend_proc: subprocess.Popen[Any] | None = None
    frontend_proc: subprocess.Popen[Any] | None = None
    job_guard = _WindowsJobGuard()
    stop_requested = False

    def _request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    signal.signal(signal.SIGINT, _request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _request_stop)

    try:
        print(f"[1/2] Starting FastAPI backend on http://{connect_host}:{api_port} ...")
        backend_proc = subprocess.Popen(backend_cmd, cwd=str(PROJECT_ROOT), env=child_env)
        job_guard.assign(backend_proc)
        wait_for_backend_ready(backend_proc, ready_url, timeout_sec=ready_timeout)
        print(f"[1/2] FastAPI backend ready (Swagger docs: http://{connect_host}:{api_port}/docs)")

        print(f"[2/2] Starting Streamlit dashboard on {ui_url} ...")
        frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(PROJECT_ROOT), env=child_env)
        job_guard.assign(frontend_proc)
        print(f"Both servers are running. Open {ui_url} (press Ctrl+C to stop both).")

        while not stop_requested:
            api_rc = backend_proc.poll()
            ui_rc = frontend_proc.poll()
            if api_rc is not None:
                print(f"FastAPI backend stopped unexpectedly with exit code {api_rc}. Shutting down frontend.", file=sys.stderr)
                return api_rc or 1
            if ui_rc is not None:
                if ui_rc == 0:
                    print("Streamlit dashboard exited. Shutting down backend.")
                    return 0
                print(f"Streamlit dashboard exited with code {ui_rc}. Shutting down backend.", file=sys.stderr)
                return ui_rc
            time.sleep(0.4)

        print("\nStopping frontend and backend servers...")
        return 0
    except KeyboardInterrupt:
        print("\nStopping frontend and backend servers...")
        return 0
    except Exception as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        if previous_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, previous_sigterm)
        terminate_process(frontend_proc, name="Streamlit frontend")
        terminate_process(backend_proc, name="FastAPI backend")
        job_guard.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for launching both FastAPI backend and Streamlit frontend."""
    settings = get_settings()
    setup_logging(settings.logging, project_root=settings.project_root)
    args = parse_args(argv, settings=settings)
    return run_fullstack(
        api_host=args.api_host,
        api_port=args.api_port,
        ui_port=args.ui_port,
        reload=bool(args.reload),
        headless=bool(args.headless),
        ready_timeout=float(args.ready_timeout),
    )


if __name__ == "__main__":
    raise SystemExit(main())
