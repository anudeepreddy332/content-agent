import json
import subprocess

import pytest

from agent import release_identity as release


def make_checkout(path, content):
    path.mkdir()
    for name in ("uv.lock", "pyproject.toml", "config.py", "main.py", "Dockerfile"):
        (path / name).write_text(content)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=Fixture", "-c",
                    "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True)
    return release.create_manifest(path, "evidence-v2")


def test_offline_rollback_keeps_both_runtime_states(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "runtime_config", lambda: {"model": "fixture"})
    stable, candidate = tmp_path / "stable", tmp_path / "candidate"
    a, b = make_checkout(stable, "previous"), make_checkout(candidate, "newer")
    for root, manifest in ((stable, a), (candidate, b)):
        (root / "outputs").mkdir()
        (root / "outputs" / "checkpoints.sqlite").write_bytes(manifest["git_sha"].encode())
        (root / "outputs" / "release.json").write_text(json.dumps(manifest))
    # Rollback selects previous immutable checkout plus its own state. It
    # does not migrate or copy a checkpoint into another contract.
    assert release.validate_manifest(candidate, b, "evidence-v2")["git_sha"] == b["git_sha"]
    assert release.validate_manifest(stable, a, "evidence-v2")["git_sha"] == a["git_sha"]
    with pytest.raises(ValueError):
        release.validate_manifest(stable, b, "evidence-v2")
    with pytest.raises(ValueError):
        release.validate_manifest(stable, a, "evidence-v1")
    for root, manifest in ((stable, a), (candidate, b)):
        assert (root / "outputs" / "checkpoints.sqlite").read_bytes() == manifest["git_sha"].encode()


def test_dirty_checkout_and_synthetic_mode_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "runtime_config", lambda: {"model": "fixture"})
    root = tmp_path / "candidate"
    manifest = make_checkout(root, "original")
    (root / "main.py").write_text("different")
    with pytest.raises(ValueError):
        release.validate_manifest(root, manifest, "evidence-v2")
    monkeypatch.setenv("HITL_TEST_MODE", "1")
    with pytest.raises(ValueError, match="real human approval"):
        release.current_identity("evidence-v2")


def test_grouped_contract_version_is_required_even_with_recomputed_digest(tmp_path, monkeypatch):
    from agent.extraction_coverage import VERSION
    monkeypatch.setattr(release, "runtime_config", lambda: {"model": "fixture"})
    root = tmp_path / "candidate"
    manifest = make_checkout(root, "original")
    assert manifest["call_a_response_contract"] == VERSION
    assert release.validate_manifest(root, manifest, "evidence-v2")["call_a_response_contract"] == VERSION
    manifest["call_a_response_contract"] = "historical-flat"
    manifest["identity_sha256"] = release.digest({k:v for k,v in manifest.items() if k != "identity_sha256"})
    with pytest.raises(ValueError):
        release.validate_manifest(root, manifest, "evidence-v2")
