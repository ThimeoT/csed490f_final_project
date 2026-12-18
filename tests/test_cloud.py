"""Cloud tier plumbing that can be tested without an instance: config expansion, .env, SSH command,
routing reasons, instance description."""
import sys
from pathlib import Path

from translator.cloud_link import CloudLink, tunnel_command
from translator.config import expand, read_env_file, write_env_values
from translator.router import Router

ROOT = Path(__file__).resolve().parents[1]


def test_expand_env_vars():
    cfg = {"cloud": {"ssh_host": "${VAST_HOST}", "ssh_port": "${VAST_PORT}", "ssh_user": "${VAST_USER:-root}"}}
    out = expand(cfg, {"VAST_HOST": "ssh5.vast.ai", "VAST_PORT": "31234"})
    assert out["cloud"] == {"ssh_host": "ssh5.vast.ai", "ssh_port": 31234, "ssh_user": "root"}
    assert expand("${MISSING}", {}) == ""


def test_env_file_roundtrip(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nVAST_USER=root\nVAST_HOST=old\n", encoding="utf-8")
    write_env_values({"VAST_HOST": "ssh5.vast.ai", "VAST_PORT": "31234"}, f)
    env = read_env_file(f)
    assert env == {"VAST_USER": "root", "VAST_HOST": "ssh5.vast.ai", "VAST_PORT": "31234"}
    assert f.read_text(encoding="utf-8").startswith("# comment")


def test_tunnel_command():
    cmd = tunnel_command({"ssh_host": "ssh5.vast.ai", "ssh_port": 31234, "ssh_user": "root",
                          "ssh_key": "", "local_port": 8001, "remote_port": 8001})
    assert cmd[0] == "ssh" and cmd[-1] == "root@ssh5.vast.ai"
    assert "-N" in cmd and cmd[cmd.index("-L") + 1] == "8001:127.0.0.1:8001"
    assert cmd[cmd.index("-p") + 1] == "31234"
    assert "BatchMode=yes" in cmd          # never waits for a password prompt


def test_cloud_link_without_host_does_not_start_ssh():
    link = CloudLink({"ssh_host": "", "local_port": 8001})
    assert link.start() == "http://127.0.0.1:8001" and link.proc is None
    link.stop()


def test_router_reasons():
    r = Router({"max_local_duration_s": 6, "max_queue_depth": 2, "min_avg_logprob": -0.8, "max_rtt_ms": 300})
    r.rtt_ms = 80
    assert r.pre_asr(8.0, 0) == "long_utterance"
    assert r.pre_asr(3.0, 3) == "edge_backlog"
    assert r.pre_asr(3.0, 0) is None
    assert r.post_asr(-1.5) == "low_asr_confidence"
    assert r.status() == {"state": "connected", "rtt_ms": 80}
    r.rtt_ms = None
    assert r.status()["state"] == "unavailable" and r.pre_asr(30.0, 9) is None


def test_describe_instance():
    sys.path.insert(0, str(ROOT / "scripts"))
    from cloud import describe

    line = describe({"id": 123, "num_gpus": 1, "gpu_name": "RTX 4090", "actual_status": "running",
                     "dph_total": 0.4, "duration": 2 * 3600})
    assert "#123" in line and "RTX 4090" in line and "$0.80" in line
