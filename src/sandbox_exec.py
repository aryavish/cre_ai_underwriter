"""Run an analysis snippet inside the sandbox container.

The image is ``python-sandbox:latest``. A missing container is started
once, with no network and no host mounts. A container that is not that
image, or that is missing those limits, is refused.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

IMAGE = "python-sandbox:latest"
CONTAINER = "sandbox"
TIMEOUT_SECONDS = 60
_MEMORY = 512 * 1024 * 1024
_NANO_CPUS = 1_000_000_000
_TMP_BYTES = 64 * 1024 * 1024
_RUNNER_PATH = Path(__file__).with_name("sandbox_runner.py")
RUNNER_SOURCE = _RUNNER_PATH.read_text(encoding="utf-8")
_SEASONALITY = Path(__file__).with_name("seasonality.py")
_LOCK = threading.Lock()

_START = (
    "docker",
    "run",
    "-d",
    "--name",
    CONTAINER,
    "--network",
    "none",
    "--read-only",
    "--tmpfs",
    "/tmp:size=64m",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--pids-limit",
    "64",
    "--memory",
    "512m",
    "--cpus",
    "1",
    "--user",
    "sandbox",
    "-e",
    "PYTHONDONTWRITEBYTECODE=1",
    IMAGE,
    "sleep",
    "infinity",
)


def build_payload(
    code: str,
    prior_results: dict[str, object] | None,
) -> dict:
    """Build the JSON body sent to the sandbox runner.

    Args:
        code: Python snippet. It assigns ``result``.
        prior_results: Earlier results already filtered by the host.

    Returns:
        The payload the runner reads from stdin.
    """
    return {
        "code": code,
        "prior_results": prior_results or {},
        "seasonality": _SEASONALITY.read_text(encoding="utf-8"),
    }


def _run(
    args: tuple[str, ...] | list[str],
) -> subprocess.CompletedProcess[str]:
    """Run one Docker command and capture its text output."""
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        check=False,
    )


def _image_id() -> tuple[str | None, str | None]:
    """Return the sandbox image id, or an error when it is missing."""
    completed = _run(
        ("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE)
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        return None, f"The python-sandbox image is not available. {detail}"
    return completed.stdout.strip(), None


def _container() -> tuple[dict | None, str | None]:
    """Return the sandbox inspect record, or None when it is absent."""
    completed = _run(("docker", "inspect", CONTAINER))
    if completed.returncode != 0:
        text = f"{completed.stderr}\n{completed.stdout}".lower()
        if "no such object" in text:
            return None, None
        detail = (completed.stderr or completed.stdout).strip()
        return None, f"The sandbox container could not be inspected. {detail}"
    records = json.loads(completed.stdout)
    if not records:
        return None, None
    return records[0], None


def _reject_reason(info: dict, image_id: str) -> str | None:
    """Return why this container is not the locked-down sandbox."""
    if info.get("Image") != image_id:
        return "image"
    host = info.get("HostConfig") or {}
    config = info.get("Config") or {}
    if host.get("NetworkMode") != "none":
        return "network"
    if not host.get("ReadonlyRootfs"):
        return "read-only root"
    if "ALL" not in (host.get("CapDrop") or []):
        return "capabilities"
    if host.get("Memory") != _MEMORY:
        return "memory"
    if host.get("NanoCpus") != _NANO_CPUS:
        return "cpu"
    if host.get("PidsLimit") != 64:
        return "process limit"
    security = [str(item) for item in (host.get("SecurityOpt") or [])]
    if not any(item.startswith("no-new-privileges") for item in security):
        return "privileges"
    tmpfs = host.get("Tmpfs") or {}
    tmp = str(tmpfs.get("/tmp", ""))
    if "64m" not in tmp.lower() and str(_TMP_BYTES) not in tmp:
        return "tmp"
    if config.get("User") != "sandbox":
        return "user"
    if host.get("Binds"):
        return "mounts"
    for mount in info.get("Mounts") or []:
        source = str(mount.get("Source", ""))
        if "docker.sock" in source:
            return "socket"
    return None


def ensure_sandbox() -> str | None:
    """Start the locked-down sandbox when it is not already running.

    Returns:
        An error message when the container must not be used, or None
        when ``docker exec`` may proceed.
    """
    image_id, image_error = _image_id()
    if image_error is not None:
        return image_error
    info, inspect_error = _container()
    if inspect_error is not None:
        return inspect_error
    if info is None:
        started = _run(_START)
        if started.returncode != 0:
            detail = (started.stderr or started.stdout).strip()
            return f"The sandbox container did not start. {detail}"
        logger.info("Started sandbox container %s", CONTAINER)
        return None
    reason = _reject_reason(info, image_id or "")
    if reason is not None:
        message = (
            "The sandbox container is not locked down "
            f"({reason})."
        )
        logger.info(
            "Sandbox container %s was not used: %s",
            CONTAINER,
            message,
        )
        return message
    if (info.get("State") or {}).get("Running"):
        logger.info("Using sandbox container %s", CONTAINER)
        return None
    resumed = _run(("docker", "start", CONTAINER))
    if resumed.returncode != 0:
        detail = (resumed.stderr or resumed.stdout).strip()
        return f"The sandbox container did not start. {detail}"
    logger.info("Started sandbox container %s", CONTAINER)
    return None


def _failure(message: str) -> dict:
    """Return a runner-shaped error with empty stdout."""
    return {
        "success": False,
        "error": message,
        "stdout": "",
        "seasonal_subject": None,
        "seasonal_comp": None,
    }


def run_in_sandbox(
    code: str,
    prior_results: dict[str, object] | None = None,
) -> dict:
    """Exec one snippet in the sandbox and return the runner object.

    There is no in-process fallback. A snippet that exceeds 60 seconds
    restarts the container so the process cannot keep running.

    Args:
        code: Python snippet. It assigns ``result``.
        prior_results: Earlier results the snippet may read by name.

    Returns:
        The runner JSON: success, result or error, stdout, and any
        seasonal frames.
    """
    payload = json.dumps(build_payload(code, prior_results))
    command = [
        "docker",
        "exec",
        "-i",
        "-u",
        "sandbox",
        CONTAINER,
        "python",
        "-c",
        RUNNER_SOURCE,
    ]
    with _LOCK:
        problem = ensure_sandbox()
        if problem is not None:
            logger.info(
                "Sandbox container %s concluded with a failure: %s",
                CONTAINER,
                problem,
            )
            return _failure(problem)
        logger.info("Running snippet in sandbox container %s", CONTAINER)
        try:
            completed = subprocess.run(
                command,
                input=payload,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            _run(("docker", "restart", CONTAINER))
            logger.info(
                "Sandbox container %s concluded with a failure: "
                "the snippet timed out and the container restarted",
                CONTAINER,
            )
            return _failure("The sandbox snippet timed out.")
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        message = f"The sandbox snippet failed. {detail}"
        logger.info(
            "Sandbox container %s concluded with a failure: %s",
            CONTAINER,
            message,
        )
        return _failure(message)
    try:
        parsed = json.loads(completed.stdout)
    except json.JSONDecodeError:
        detail = (completed.stdout or "").strip()[:500]
        message = f"The sandbox did not return JSON. {detail}"
        logger.info(
            "Sandbox container %s concluded with a failure: %s",
            CONTAINER,
            message,
        )
        return _failure(message)
    if not isinstance(parsed, dict):
        message = "The sandbox did not return a result object."
        logger.info(
            "Sandbox container %s concluded with a failure: %s",
            CONTAINER,
            message,
        )
        return _failure(message)
    logger.info("Sandbox container %s concluded", CONTAINER)
    return parsed
