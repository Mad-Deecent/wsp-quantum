#!/usr/bin/env python3
"""Attach a PII-scrubbed infra_profile block to Track B.1 census JSONs.

Adds a generic runtime-context block (compute class, namespace, runtime
image digest, PVC name, model paths, tool versions, timestamp) to each
census JSON in place. Deliberately EXCLUDES node hostnames, internal
domains, job-internal hostnames, and any credentials/tokens. Idempotent:
overwrites any pre-existing infra_profile key.

Usage:
  attach_infra_profile.py [CENSUS_JSON ...]

Defaults to the two Track B.1 pair outputs under /work/track_b1/.
Exits non-zero if a target is missing or not valid JSON.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TARGETS = [
    "/work/track_b1/census_pair1_qwen25_to_orz.json",
    "/work/track_b1/census_pair2_qwen25_to_simplerlzoo.json",
]

# Generic, shareable runtime context. Keep this free of hostnames/domains/tokens.
_INFRA_BASE = {
    "compute": "single-node kubernetes worker; census is CPU-only (no GPU requested)",
    "namespace": "wsp-experiments",
    "runtime_image": (
        "docker.io/unsloth/unsloth@"
        "sha256:16383ed66066efe49cf1523f5b15c0effaeabd7fa6c4690c9c6f9f4910dedafe"
    ),
    "pvc": "wsp-work",
    "model_paths": [
        "/work/models/Qwen2.5-7B",
        "/work/models/Open-Reasoner-Zero-7B",
        "/work/models/Qwen-2.5-7B-SimpleRL-Zoo",
    ],
}


def _tool_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for mod in ("torch", "transformers", "safetensors"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            versions[mod] = "unavailable"
    return versions


def build_infra_profile() -> dict:
    profile = dict(_INFRA_BASE)
    profile["tool_versions"] = _tool_versions()
    profile["timestamps"] = {
        "attached_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")
    }
    return profile


def main(argv: list) -> int:
    targets = argv[1:] or DEFAULT_TARGETS
    profile = build_infra_profile()
    rc = 0
    for t in targets:
        p = Path(t)
        if not p.is_file():
            print(f"ERROR: missing census JSON: {t}", file=sys.stderr)
            rc = 1
            continue
        data = json.loads(p.read_text())
        data["infra_profile"] = profile
        p.write_text(json.dumps(data, indent=2) + "\n")
        print(f"ATTACHED infra_profile -> {p}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
