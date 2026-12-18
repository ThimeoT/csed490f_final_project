"""Load a YAML configuration (one file per condition, see configs/).

Values written `${NAME}` or `${NAME:-default}` are replaced by environment variables. Variables are
also read from the untracked `.env` file at the repository root (real environment variables win).
This keeps machine-specific values (the Vast.ai SSH host / port, which change at every rental) out of
the YAML files and out of git.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
REQUIRED = ("name", "vad", "asr", "mt", "tts", "pipeline")
_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def write_env_values(updates: dict[str, str], path: Path = ENV_FILE) -> None:
    """Set / replace keys in .env, keeping the other lines."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    done = set()
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if key in updates:
            lines[i] = f"{key}={updates[key]}"
            done.add(key)
    lines += [f"{k}={v}" for k, v in updates.items() if k not in done]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def expand(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {k: expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, env) for v in value]
    if isinstance(value, str):
        out = _VAR.sub(lambda m: env.get(m.group(1), m.group(2) or ""), value)
        return int(out) if out.isdigit() and _VAR.search(value) else out
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = expand(cfg, {**read_env_file(), **os.environ})
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing sections {missing}")
    cfg.setdefault("source_lang", "auto")
    cfg.setdefault("router", {"enabled": False})
    cfg.setdefault("cloud", {})
    return cfg
