"""Offline immutable release identity; never read or expose credentials."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from agent.evidence_v2 import V1, V2, digest


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes(root):
    files = [root / n for n in ("uv.lock", "pyproject.toml", "config.py", "main.py", "Dockerfile")]
    for directory, pattern in (("agent", "*.py"), ("api", "*.py"), ("prompts", "*.md"),
                               ("static", "*"), ("observability", "*.py")):
        files.extend(p for p in (root / directory).rglob(pattern) if p.is_file())
    return {str(p.relative_to(root)): _hash(p) for p in sorted(set(files))}


def runtime_config():
    import config
    return {key: getattr(config, key) for key in (
        "DEEPSEEK_MODEL", "COST_GATE_USD", "MAX_ITERATIONS", "UVR_THRESHOLD",
        "REFLECTION_THRESHOLD", "LLM_TIMEOUT_S", "KB_BACKEND",
        "DEEPSEEK_INPUT_COST_PER_M", "DEEPSEEK_OUTPUT_COST_PER_M")}


def create_manifest(root, version):
    root = Path(root).resolve()
    if version not in (V1, V2):
        raise ValueError("unknown contract")
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("tracked checkout is dirty")
    core = {"manifest_version": 1, "git_sha": sha, "evidence_contract": version,
            "source_sha256": _source_hashes(root), "runtime_config": runtime_config()}
    return {**core, "identity_sha256": digest(core)}


def validate_manifest(root, manifest, version):
    root = Path(root).resolve()
    core = {key: value for key, value in manifest.items() if key != "identity_sha256"}
    if (manifest.get("manifest_version") != 1 or manifest.get("evidence_contract") != version
            or manifest.get("identity_sha256") != digest(core)
            or manifest.get("source_sha256") != _source_hashes(root)
            or manifest.get("runtime_config") != runtime_config()):
        raise ValueError("release identity mismatch")
    if (root / ".git").exists():
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if sha != manifest.get("git_sha"):
            raise ValueError("release commit mismatch")
    return {"git_sha": manifest["git_sha"], "identity_sha256": manifest["identity_sha256"],
            "evidence_contract": version}


def current_identity(version):
    path = os.environ.get("CONTENT_RELEASE_MANIFEST")
    if not path:
        if version == V2:
            raise ValueError("V2 requires an explicit immutable release manifest")
        return None
    return validate_manifest(Path(__file__).resolve().parents[1], json.loads(Path(path).read_text()), version)


def compatible(state):
    """Historical V1 state may be opened by V1; V2 must match the pinned release."""
    from agent.evidence_v2 import contract
    version = contract(state)
    if version == V1:
        return os.environ.get("CONTENT_EVIDENCE_CONTRACT", V1) == V1
    if version != V2 or os.environ.get("CONTENT_EVIDENCE_CONTRACT", V1) != V2:
        return False
    try:
        return state.get("release_identity") == current_identity(version)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return False
