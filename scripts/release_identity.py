"""Offline candidate identity and rollback inspection (never deploys)."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.release_identity import create_manifest, validate_manifest

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("create", "check"))
    p.add_argument("--contract", choices=("evidence-v1", "evidence-v2"), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "create":
        manifest = create_manifest(ROOT, args.contract)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(args.manifest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(manifest, out, indent=2, sort_keys=True)
    else:
        manifest = json.loads(args.manifest.read_text())
    print(json.dumps(validate_manifest(ROOT, manifest, args.contract), sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"identity": "rejected", "error_class": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)
