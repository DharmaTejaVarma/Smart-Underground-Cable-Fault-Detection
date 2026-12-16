"""Unit and live-boot tests for the unified single-command full-stack launcher."""

from __future__ import annotations

from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import pytest
import requests

from src.run import build_child_env, build_server_commands, connect_host_for, is_port_in_use, parse_args, wait_for_backend_ready


def _reserve_free_port() -> int:
    """Reserve an unused localhost TCP port for isolated server startup tests."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_unified_launcher_env_and_commands() -> None:
    """Verify host mapping, synchronized env URLs, and uvicorn/streamlit CLI assembly."""
    assert connect_host_for("0.0.0.0") == "127.0.0.1"
    assert connect_host_for("127.0.0.1") == "127.0.0.1"

    env = build_child_env("0.0.0.0", 8100, 8600, base_env={})
    assert env["API_HOST"] == "0.0.0.0"
    assert env["API_PORT"] == "8100"
    assert env["API_BASE_URL"] == "http://127.0.0.1:8100"
    assert env["STREAMLIT_SERVER_PORT"] == "8600"

    backend_cmd, frontend_cmd = build_server_commands(
        sys.executable,
        "127.0.0.1",
        8100,
        8600,
        reload=True,
        headless=True,
    )
    assert backend_cmd[:5] == [sys.executable, "-m", "uvicorn", "src.api.main:app", "--host"]
    assert "--reload" in backend_cmd
    assert frontend_cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert "--server.headless" in frontend_cmd

    args = parse_args(["--api-port", "8105", "--ui-port", "8605", "--headless"])
    assert args.api_port == 8105
    assert args.ui_port == 8605
    assert args.headless is True


def test_wait_for_backend_ready_fails_fast_on_premature_exit() -> None:
    """Verify wait_for_backend_ready raises immediately when backend subprocess terminates."""
    failing_proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    failing_proc.wait(timeout=5)
    with pytest.raises(RuntimeError, match="exited prematurely"):
        wait_for_backend_ready(failing_proc, "http://127.0.0.1:59999/health/ready", timeout_sec=2.0)


@pytest.mark.integration
def test_single_command_launcher_starts_both_backend_and_frontend() -> None:
    """Verify `python run.py` boots both FastAPI backend and Streamlit UI together."""
    project_root = Path(__file__).resolve().parents[1]
    api_port = _reserve_free_port()
    ui_port = _reserve_free_port()
    while ui_port == api_port:
        ui_port = _reserve_free_port()

    proc = subprocess.Popen(
        [
            sys.executable,
            "run.py",
            "--api-port",
            str(api_port),
            "--ui-port",
            str(ui_port),
            "--headless",
        ],
        cwd=str(project_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    api_health_url = f"http://127.0.0.1:{api_port}/health/ready"
    ui_url = f"http://127.0.0.1:{ui_port}"
    try:
        api_ready: dict[str, Any] | None = None
        ui_status: int | None = None
        deadline = time.time() + 45.0

        while time.time() < deadline:
            if proc.poll() is not None:
                out, _ = proc.communicate(timeout=5)
                raise AssertionError(
                    f"run.py exited unexpectedly (rc={proc.returncode}): {out.decode(errors='ignore')}"
                )
            try:
                if api_ready is None:
                    resp_api = requests.get(api_health_url, timeout=1.5)
                    if resp_api.status_code == 200:
                        api_ready = resp_api.json()
                if ui_status is None:
                    resp_ui = requests.get(ui_url, timeout=1.5)
                    if resp_ui.status_code == 200:
                        ui_status = resp_ui.status_code
                if api_ready is not None and ui_status == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.4)

        assert api_ready is not None, "FastAPI backend did not become ready via run.py"
        assert api_ready["status"] == "ready"
        assert api_ready["database"]["connected"] is True
        assert ui_status == 200, "Streamlit frontend did not become reachable via run.py"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        # Allow Windows Job Object kernel cleanup to close child sockets
        deadline_cleanup = time.time() + 5.0
        while time.time() < deadline_cleanup and (
            is_port_in_use("127.0.0.1", api_port) or is_port_in_use("127.0.0.1", ui_port)
        ):
            time.sleep(0.2)

    assert not is_port_in_use("127.0.0.1", api_port), f"Backend port {api_port} stayed open after shutdown"
    assert not is_port_in_use("127.0.0.1", ui_port), f"Frontend port {ui_port} stayed open after shutdown"
