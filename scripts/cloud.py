"""Manage the cloud tier (Vast.ai RTX 4090) with clear feedback. Renting stays manual (vast.ai website).

    python scripts/cloud.py up        # after renting: find the instance, write .env, install + start the cloud server
    python scripts/cloud.py status    # instances and cost so far, tunnel, cloud server health
    python scripts/cloud.py down      # destroy the instance(s) and CHECK that none is left (billing stopped)
    python scripts/cloud.py up --host ssh5.vast.ai --port 12345
                                      # instance rented by a TEAM (no API access): give the SSH address shown
                                      # on the instance card ("Connect"); destroy it on the website afterwards

Needs the Vast.ai CLI (`pip install vastai`) with your API key stored once:
    vastai set api-key <YOUR_KEY>      (vast.ai console > Account > API Keys)
and the SSH key you registered on Vast.ai (as in Lab 9). Runs on the Pi or the laptop.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from translator.cloud_link import ssh_base_args  # noqa: E402
from translator.config import read_env_file, write_env_values  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.system("")  # enables ANSI colours in the Windows console
GREEN, RED, YELLOW, BOLD, END = "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[0m"
OK, FAIL, WARN = f"{GREEN}✓{END}", f"{RED}✗{END}", f"{YELLOW}!{END}"
HEALTH_CMD = ("python3 -c \"import urllib.request;"
              "print(urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=5).read().decode())\"")


# ---------------------------------------------------------------- Vast.ai CLI
def vast(*args: str) -> str:
    # look in PATH, then next to this Python (venv not activated)
    exe = shutil.which("vastai") or shutil.which("vastai", path=str(Path(sys.executable).parent))
    if exe is None:
        sys.exit(f"{FAIL} Vast.ai CLI not found. Install it: pip install vastai")
    r = subprocess.run([exe, *args], capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        if "api key" in msg.lower() or "401" in msg or "unauthorized" in msg.lower():
            sys.exit(f"{FAIL} Vast.ai API key missing or invalid. Store it once: vastai set api-key <YOUR_KEY>")
        sys.exit(f"{FAIL} vastai {' '.join(args)} failed: {msg}")
    # with --raw the CLI may print its JSON error on stderr and exit with code 0
    return r.stdout if r.stdout.strip() else r.stderr


def list_instances() -> list[dict]:
    out = vast("show", "instances", "--raw")
    if not out.strip():   # an empty answer is an error, never "no instance"
        sys.exit(f"{FAIL} empty answer from Vast.ai: cannot tell whether an instance is running. "
                 f"Check the vast.ai Instances page.")
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        sys.exit(f"{FAIL} unexpected answer from Vast.ai: {out[:200]}")
    # the CLI exits with code 0 even on errors: never treat an error as "no instance"
    if isinstance(data, dict) and data.get("error"):
        if data.get("status_code") in (401, 403):
            sys.exit(f"{FAIL} Vast.ai refused the request ({data.get('msg')}). "
                     f"Store your API key once: vastai set api-key <YOUR_KEY>")
        sys.exit(f"{FAIL} Vast.ai error: {data.get('msg')}")
    if isinstance(data, dict):
        data = data.get("instances")
    if not isinstance(data, list):
        sys.exit(f"{FAIL} unexpected answer from Vast.ai: {out[:200]}")
    return data


def describe(inst: dict) -> str:
    hours = (inst.get("duration") or 0) / 3600
    dph = inst.get("dph_total") or 0.0
    gpu = f"{inst.get('num_gpus') or 1}x {inst.get('gpu_name', '?')}"
    return (f"#{inst['id']}  {gpu}  status={inst.get('actual_status')}  ${dph:.3f}/h  "
            f"age {hours:.2f} h  ≈ ${dph * hours:.2f} so far")


def pick_instance(instances: list[dict], wanted: int | None) -> dict:
    if wanted is not None:
        match = [i for i in instances if i["id"] == wanted]
        if not match:
            sys.exit(f"{FAIL} instance #{wanted} not found in your account")
        return match[0]
    if not instances:
        sys.exit(f"{FAIL} no instance in your account. Rent an RTX 4090 on vast.ai first "
                 f"(NVIDIA CUDA template, 64 GB disk, as in Lab 9), then run `cloud.py up` again.")
    if len(instances) > 1:
        print(f"{WARN} several instances found, use --id:")
        for i in instances:
            print("    " + describe(i))
        sys.exit(1)
    return instances[0]


# ---------------------------------------------------------------- SSH helpers
def ssh_args(inst: dict, env: dict) -> list[str]:
    return ssh_base_args(inst["ssh_host"], inst["ssh_port"], env.get("VAST_USER") or "root",
                         env.get("VAST_SSH_KEY") or "")


def ssh_run(inst: dict, env: dict, cmd: str, stream: bool = False, timeout: float = 60) -> subprocess.CompletedProcess:
    args = ssh_args(inst, env) + [cmd]
    if stream:   # print the remote output live, indented
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print("      " + line.rstrip())
        p.wait()
        return subprocess.CompletedProcess(args, p.returncode)
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def remote_health(inst: dict, env: dict) -> dict | None:
    try:
        r = ssh_run(inst, env, HEALTH_CMD, timeout=30)
        return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def show_health(h: dict) -> None:
    g = h.get("gpu", {})
    print(f"      GPU {g.get('name', '?')}  {g.get('memory_used_mb', '?')}/{g.get('memory_total_mb', '?')} MB  "
          f"util {g.get('util_pct', '?')}%")
    print(f"      models: {h['asr_model']} + {h['mt_model']} ({h['compute_type']})")
    print(f"      uptime {h['uptime_min']} min, {h['requests']} requests, idle {h['idle_min']} min "
          f"(auto-stop after {h['idle_stop_min']:.0f} min idle)")


# ---------------------------------------------------------------- commands
def cmd_up(args) -> None:
    env = read_env_file()
    print(f"{BOLD}Cloud tier: setup of the rented Vast.ai instance{END}")

    print("[1/6] Looking for your instance ...", end=" ", flush=True)
    if args.host:   # manual mode: no Vast.ai API (instance rented by a team)
        inst = {"id": None, "ssh_host": args.host, "ssh_port": args.port, "actual_status": "running"}
    else:
        inst = pick_instance(list_instances(), args.id)
    t0 = time.time()
    while inst.get("actual_status") != "running":
        if time.time() - t0 > 600:
            sys.exit(f"\n{FAIL} instance #{inst['id']} still '{inst.get('actual_status')}' after 10 min")
        print(f"\n      status '{inst.get('actual_status')}', waiting ...", end="", flush=True)
        time.sleep(15)
        inst = pick_instance(list_instances(), inst["id"])
    print(f"{OK}\n      {describe(inst) if inst['id'] else f'{args.host}:{args.port} (manual mode)'}")

    print("[2/6] Writing VAST_HOST / VAST_PORT to .env ...", end=" ", flush=True)
    write_env_values({"VAST_HOST": inst["ssh_host"], "VAST_PORT": str(inst["ssh_port"])})
    env = read_env_file()
    print(f"{OK}  {inst['ssh_host']}:{inst['ssh_port']}")

    print("[3/6] SSH connection ...", end=" ", flush=True)
    for attempt in range(6):
        r = ssh_run(inst, env, "echo ok", timeout=30)
        if r.returncode == 0:
            break
        time.sleep(10)
    else:
        sys.exit(f"{FAIL}\n      {r.stderr.strip()}\n      Is your SSH public key added to the instance (Lab 9, step 1)?")
    print(OK)

    print("[4/6] Copying cloud/ to the instance ...", end=" ", flush=True)
    scp = ["scp", "-P", str(inst["ssh_port"]), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if env.get("VAST_SSH_KEY"):
        scp += ["-i", env["VAST_SSH_KEY"]]
    files = [str(p) for p in (ROOT / "cloud").iterdir() if p.is_file()]
    ssh_run(inst, env, "mkdir -p ~/cloud")
    r = subprocess.run(scp + files + [f"{env.get('VAST_USER') or 'root'}@{inst['ssh_host']}:~/cloud/"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{FAIL}\n      {r.stderr.strip()}")
    print(f"{OK}  {len(files)} files")

    print("[5/6] Installing dependencies and models (long the first time) ...")
    if ssh_run(inst, env, "bash ~/cloud/setup.sh", stream=True).returncode != 0:
        sys.exit(f"{FAIL} setup failed (see the output above)")
    print(f"      {OK}")

    print("[6/6] Starting the cloud server ...")
    ssh_run(inst, env, f"IDLE_STOP_MIN={args.idle_stop_min} bash ~/cloud/start.sh", stream=True)
    t0 = time.time()
    while (h := remote_health(inst, env)) is None or not h.get("ready"):
        if time.time() - t0 > 1200:
            print(f"      {FAIL} not ready after 20 min, last lines of server.log:")
            ssh_run(inst, env, "tail -n 20 ~/cloud/server.log", stream=True)
            sys.exit(1)
        print(f"      loading models ... ({(time.time() - t0) / 60:.1f} min)", flush=True)
        time.sleep(20)
    print(f"      {OK} cloud server ready")
    show_health(h)
    print(f"\n{GREEN}{BOLD}Cloud tier ready.{END} Run an S3 config on the Pi, e.g. "
          f"`python bench/run_bench.py configs/s3_hybrid.yaml`")
    print(f"{YELLOW}When you are done: python scripts/cloud.py down{END}")


def cmd_status(args) -> None:
    env = read_env_file()
    instances = list_instances()
    print(f"{BOLD}Vast.ai instances{END}")
    if not instances:
        print(f"  {OK} none: nothing is billed")
    for i in instances:
        print(f"  {WARN if i.get('actual_status') == 'running' else ' '} {describe(i)}")

    print(f"{BOLD}Tunnel to the cloud tier (from this machine){END}")
    try:
        urllib.request.urlopen("http://127.0.0.1:8001/ping", timeout=3)
        print(f"  {OK} open: http://127.0.0.1:8001 answers")
    except Exception:
        print("  - not open here (normal if no S3 run is active on this machine)")

    print(f"{BOLD}Cloud server{END}")
    running = [i for i in instances if i.get("actual_status") == "running"]
    if not running:
        print("  - no running instance")
    for i in running:
        h = remote_health(i, env)
        if h is None:
            print(f"  {FAIL} #{i['id']}: cloud server not responding (run `cloud.py up`)")
        else:
            print(f"  {OK} #{i['id']}: {'ready' if h.get('ready') else 'loading'}")
            show_health(h)


def cmd_down(args) -> None:
    instances = list_instances()
    if not instances:
        print(f"{OK} No instance in your account: nothing is billed.")
        return
    for inst in instances:
        print(describe(inst))
        if not args.yes:
            ans = input(f"Destroy instance #{inst['id']}? Everything on it is deleted. [y/N] ").strip().lower()
            if ans != "y":
                print(f"{WARN} instance #{inst['id']} kept: it is still billed")
                continue
        vast("destroy", "instance", str(inst["id"]), "-y")
        print(f"{OK} destroy requested for #{inst['id']}")

    print("Checking with Vast.ai that the instances are gone ...", end=" ", flush=True)
    t0 = time.time()
    while (left := list_instances()) and time.time() - t0 < 120:
        time.sleep(5)
    if left:
        print(f"{FAIL}\n{RED}{BOLD}Still in your account (still billed):{END}")
        for i in left:
            print("  " + describe(i))
        print("Check on the vast.ai website (Instances page).")
        sys.exit(1)
    write_env_values({"VAST_HOST": "", "VAST_PORT": ""})
    print(f"{OK}\n{GREEN}{BOLD}0 instances left: billing stopped.{END} (.env cleared)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="set up and start the cloud server on the rented instance")
    up.add_argument("--id", type=int, help="instance id (if you have several)")
    up.add_argument("--host", help="manual mode, without the Vast.ai API: SSH host of the instance")
    up.add_argument("--port", type=int, help="manual mode: SSH port of the instance")
    up.add_argument("--idle-stop-min", type=float, default=30,
                    help="the instance stops itself after this many idle minutes (0 = never)")
    sub.add_parser("status", help="instances, cost so far, tunnel and server health")
    down = sub.add_parser("down", help="destroy the instance(s) and verify that none is left")
    down.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()
    if args.cmd == "up" and bool(args.host) != bool(args.port):
        ap.error("--host and --port go together")
    {"up": cmd_up, "status": cmd_status, "down": cmd_down}[args.cmd](args)


if __name__ == "__main__":
    main()
