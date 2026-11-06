"""Owned OpenPI GPU replicas and SSH tunnels for this project's simulations."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time
import uuid

from ..policies.openpi.client import OpenPIClientConfig, OpenPIWebsocketPolicy


# Runs inside the OpenPI environment without importing JAX. EOF, lost
# heartbeat, or a termination signal always reaps this replica's process group.
# In SSH mode this also bounds the lifetime after a client/network crash.
REPLICA_GUARD = r"""
import json, os, select, signal, subprocess, sys, time
spec = json.loads(sys.argv[1])
child = None

def terminate(signum, frame):
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, terminate)
signal.signal(signal.SIGINT, terminate)
try:
    child = subprocess.Popen([sys.executable, *spec], start_new_session=True)
    deadline = time.monotonic() + 30.
    while child.poll() is None:
        readable, _, _ = select.select([sys.stdin], [], [], .25)
        if readable:
            data = os.read(sys.stdin.fileno(), 4096)
            if not data:
                break
            deadline = time.monotonic() + 30.
        if time.monotonic() > deadline:
            break
    if child.poll() is not None:
        raise SystemExit(child.returncode)
finally:
    if child is not None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=8.)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
"""


@dataclass(frozen=True)
class OpenPIServiceConfig:
    gpu_ids: tuple[int, ...]
    openpi_root: str
    policy_config: str
    checkpoint: str
    asset_id: str | None = None
    server_host: str | None = None
    uv: str = "uv"
    port_base: int = 8000
    local_port_base: int = 8000
    startup_timeout: float = 900.0
    request_timeout: float = 180.0
    memory_fraction: float = 0.75
    # Optional policy-only launcher for a documented legacy input/output
    # contract. Simulation, scheduling and lifecycle remain this same backend.
    server_entrypoint: str = "scripts/serve_policy.py"

    def __post_init__(self):
        if (
            not 1 <= len(self.gpu_ids) <= 7
            or len(set(self.gpu_ids)) != len(self.gpu_ids)
            or any(type(gpu) is not int or gpu < 0 for gpu in self.gpu_ids)
        ):
            raise ValueError("Select 1 to 7 distinct nonnegative GPU ids")
        if not all(
            value.strip()
            for value in (self.openpi_root, self.policy_config, self.checkpoint, self.uv, self.server_entrypoint)
        ):
            raise ValueError(
                "OpenPI root, policy config, checkpoint and uv executable are required"
            )
        if self.server_host is not None and (
            not self.server_host or self.server_host.startswith("-")
        ):
            raise ValueError("server_host must be an SSH destination, not an option")
        for port in (self.port_base, self.local_port_base):
            if not 1 <= port <= 65535 - len(self.gpu_ids) + 1:
                raise ValueError("Replica port range is invalid")
        if any(
            not math.isfinite(v) or v <= 0 for v in (self.startup_timeout, self.request_timeout)
        ):
            raise ValueError("Service timeouts must be positive and finite")
        if not 0.0 < self.memory_fraction <= 1.0:
            raise ValueError("GPU memory fraction must be in (0,1]")

    @property
    def model_identity(self):
        identity = dict(
            policy_config=self.policy_config,
            checkpoint_path=self.checkpoint,
            asset_id=self.asset_id,
        )
        if self.server_entrypoint != "scripts/serve_policy.py":
            identity["server_entrypoint"] = self.server_entrypoint
        return identity


def ssh_command(host: str, command: str, forwards: tuple[str, ...] = ()) -> list[str]:
    args = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ExitOnForwardFailure=yes",
    ]
    for forward in forwards:
        args.extend(("-L", forward))
    return [*args, host, "bash -lc " + shlex.quote(command)]


@dataclass
class ServiceEndpoint:
    gpu_id: int
    port: int
    process: subprocess.Popen
    log_path: Path
    metadata: dict | None = None


class ManagedOpenPIServices:
    """Start, identify, heartbeat and reap only replicas owned by this run."""

    def __init__(self, config: OpenPIServiceConfig, run_dir: Path):
        self.config = config
        self.run_dir = run_dir
        self.run_id = uuid.uuid4().hex
        self.endpoints: list[ServiceEndpoint] = []
        self._last_pulse = 0.0

    def check_gpus(self):
        command = ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"]
        if self.config.server_host:
            command = ssh_command(self.config.server_host, shlex.join(command))
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
        available = {int(line.strip()) for line in result.stdout.splitlines() if line.strip()}
        missing = set(self.config.gpu_ids) - available
        if missing:
            raise ValueError(f"Requested GPU ids unavailable on model host: {sorted(missing)}")

    def launch_command(self, gpu: int, index: int) -> tuple[list[str], dict, str | None]:
        config = self.config
        port = config.port_base + index
        script = [
            config.server_entrypoint,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tasktol-run-id",
            self.run_id,
            "policy:checkpoint",
            "--policy.config",
            config.policy_config,
            "--policy.dir",
            config.checkpoint,
        ]
        if config.asset_id:
            script.extend(("--policy.asset-id", config.asset_id))
        environment = {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "XLA_PYTHON_CLIENT_MEM_FRACTION": str(config.memory_fraction),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
        command = [
            config.uv,
            "run",
            "--no-sync",
            "python",
            "-u",
            "-c",
            REPLICA_GUARD,
            json.dumps(script),
        ]
        if config.server_host:
            remote = (
                "cd "
                + shlex.quote(config.openpi_root)
                + " && exec "
                + shlex.join(
                    [
                        "env",
                        *(f"{key}={value}" for key, value in environment.items()),
                        *command,
                    ]
                )
            )
            forward = f"127.0.0.1:{config.local_port_base + index}:127.0.0.1:{port}"
            return ssh_command(config.server_host, remote, (forward,)), os.environ.copy(), None
        return command, dict(os.environ, **environment), str(Path(config.openpi_root).resolve())

    def start(self):
        self.check_gpus()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            for index, gpu in enumerate(self.config.gpu_ids):
                port = (
                    self.config.local_port_base
                    if self.config.server_host
                    else self.config.port_base
                ) + index
                # Never connect our workers to an unrelated process on a used port.
                with socket.socket() as probe:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(("127.0.0.1", port))
                command, environment, cwd = self.launch_command(gpu, index)
                log_path = self.run_dir / f"gpu_{gpu}_{self.run_id}.log"
                with log_path.open("wb") as log:
                    process = subprocess.Popen(
                        command,
                        cwd=cwd,
                        env=environment,
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                self.endpoints.append(ServiceEndpoint(gpu, port, process, log_path))
            self.pulse(force=True)
        except BaseException:
            self.close()
            raise

    def pulse(self, *, force=False):
        now = time.monotonic()
        if not force and now - self._last_pulse < 2.0:
            self.check_alive()
            return
        self.check_alive()
        for endpoint in self.endpoints:
            try:
                endpoint.process.stdin.write(b".\n")
                endpoint.process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError(
                    f"GPU {endpoint.gpu_id} supervisor disconnected; see {endpoint.log_path}"
                ) from error
        self._last_pulse = now

    def check_alive(self):
        for endpoint in self.endpoints:
            code = endpoint.process.poll()
            if code is not None:
                raise RuntimeError(
                    f"GPU {endpoint.gpu_id} service exited ({code}); see {endpoint.log_path}"
                )

    def probe(self, endpoint: ServiceEndpoint) -> dict:
        # An SSH handshake may span several network round trips. Keep the fast
        # local poll, but allow remote readiness to complete on higher RTT links.
        connect_timeout = 5.0 if self.config.server_host else 0.3
        policy = OpenPIWebsocketPolicy(
            OpenPIClientConfig(
                port=endpoint.port,
                connect_timeout=connect_timeout,
                request_timeout=0.3,
            )
        )
        try:
            metadata = policy.server_metadata
            if metadata.get("tasktol_run_id") != self.run_id:
                raise RuntimeError(f"Unowned service on port {endpoint.port}; refusing to use it")
            if (
                metadata.get("policy_config") != self.config.policy_config
                or metadata.get("checkpoint_path") != self.config.checkpoint
            ):
                raise RuntimeError(f"GPU {endpoint.gpu_id} serves a different model")
            if self.config.asset_id and metadata.get("asset_id") != self.config.asset_id:
                raise RuntimeError(f"GPU {endpoint.gpu_id} has a different normalization asset id")
            if (self.config.server_entrypoint != "scripts/serve_policy.py"
                    and metadata.get("server_entrypoint") != self.config.server_entrypoint):
                raise RuntimeError(f"GPU {endpoint.gpu_id} has a different policy entrypoint")
            if metadata.get("tasktol_sampling", {}).get("version") != 1:
                raise RuntimeError(
                    "OpenPI needs TaskTol sampling protocol v1; update the server checkout"
                )
            return metadata
        finally:
            policy.close()

    def close(self):
        # EOF first: the guard cleans the model group locally or across SSH.
        for endpoint in self.endpoints:
            if endpoint.process.stdin and not endpoint.process.stdin.closed:
                try:
                    endpoint.process.stdin.close()
                except OSError:
                    pass
        deadline = time.monotonic() + 12.0
        for endpoint in self.endpoints:
            process = endpoint.process
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
