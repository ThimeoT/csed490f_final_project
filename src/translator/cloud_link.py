"""Edge -> cloud connection: the Raspberry Pi opens and watches the SSH tunnel to the Vast.ai instance.

    ssh -N -L <local_port>:127.0.0.1:<remote_port> -p <ssh_port> <user>@<ssh_host>

is what Lab 9 typed by hand; here it is started with the pipeline, restarted if it dies, and closed at
exit. The cloud server listens on 127.0.0.1 of the instance only, so it is never exposed publicly.
If `ssh_host` is empty, no tunnel is started and the cloud tier is expected at http://127.0.0.1:<local_port>
(tunnel opened by hand), which also makes local testing possible.
"""
from __future__ import annotations

import atexit
import logging
import shutil
import subprocess
import time

log = logging.getLogger("cloud_link")


def ssh_base_args(host: str, port: int | str, user: str = "root", key: str = "") -> list[str]:
    """Common SSH options: never prompt (BatchMode), accept the host key of a newly rented instance,
    detect a dead connection within ~45 s."""
    args = ["ssh", "-p", str(port),
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=10"]
    if key:
        args += ["-i", key]
    return args + [f"{user}@{host}"]


def tunnel_command(cfg: dict) -> list[str]:
    base = ssh_base_args(cfg["ssh_host"], cfg["ssh_port"], cfg.get("ssh_user") or "root", cfg.get("ssh_key") or "")
    fwd = f"{cfg.get('local_port', 8001)}:127.0.0.1:{cfg.get('remote_port', 8001)}"
    return base[:-1] + ["-N", "-o", "ExitOnForwardFailure=yes", "-L", fwd, base[-1]]


class CloudLink:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.url = f"http://127.0.0.1:{cfg.get('local_port', 8001)}"
        self.proc: subprocess.Popen | None = None
        self.managed = bool(cfg.get("ssh_host"))
        self.restarts = 0

    def start(self) -> str:
        if not self.managed:
            log.warning("cloud: no ssh_host (VAST_HOST empty in .env) -> no automatic tunnel; "
                        "expecting the cloud tier at %s (run `python scripts/cloud.py up` first)", self.url)
            return self.url
        if shutil.which("ssh") is None:
            raise RuntimeError("cloud: the `ssh` command was not found on this machine")
        self._spawn()
        atexit.register(self.stop)
        return self.url

    def _spawn(self) -> None:
        cmd = tunnel_command(self.cfg)
        log.info("cloud: opening SSH tunnel %s:%s -> %s", self.cfg["ssh_host"], self.cfg["ssh_port"], self.url)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, text=True)
        time.sleep(1.0)
        if self.proc.poll() is not None:
            err = (self.proc.stderr.read() or "").strip()
            log.error("cloud: SSH tunnel failed to start: %s", err or f"exit code {self.proc.returncode}")

    def ensure_alive(self) -> None:
        """Called by the router's probe loop: restarts the tunnel if the ssh process died."""
        if self.managed and self.proc is not None and self.proc.poll() is not None:
            self.restarts += 1
            delay = min(30, 2 ** min(self.restarts, 5))
            log.warning("cloud: SSH tunnel is down (exit code %s), restarting in %d s (attempt %d)",
                        self.proc.returncode, delay, self.restarts)
            time.sleep(delay)
            self._spawn()

    def is_open(self) -> bool:
        return not self.managed or (self.proc is not None and self.proc.poll() is None)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            log.info("cloud: SSH tunnel closed")
        self.proc = None


REMINDER = ("Reminder: the Vast.ai instance keeps billing until it is destroyed. "
            "Check with `python scripts/cloud.py status`, destroy with `python scripts/cloud.py down`.")
