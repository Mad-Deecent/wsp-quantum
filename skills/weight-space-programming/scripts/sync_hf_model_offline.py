#!/usr/bin/env python3
"""Zero-dependency offline Hugging Face model syncer (stdlib + curl).

Downloads safetensors, configs, and tokenizer files to an NFS directory,
verifying exact byte sizes against the HF Hub tree API with atomic .part renames.
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request

ALLOW_EXT = (".safetensors", ".json", ".txt", ".model", ".jinja")


def sync_repo(repo: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    t0 = time.time()
    url = f"https://huggingface.co/api/models/{repo}/tree/main"
    req = urllib.request.Request(url, headers={"User-Agent": "nyx-wsp-sync/1.0"})
    files = json.loads(urllib.request.urlopen(req, timeout=30).read())
    wanted = [
        f
        for f in files
        if f.get("type") == "file"
        and (f["path"].endswith(ALLOW_EXT) or f["path"].startswith("tokenizer"))
    ]
    print(f"[{repo}] {len(wanted)} files -> {dest}", flush=True)
    for f in wanted:
        rel = f["path"]
        expected_sz = int((f.get("lfs") or {}).get("size") or f.get("size") or 0)
        out = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out) and expected_sz > 0 and os.path.getsize(out) == expected_sz:
            print(f"  skip (verified {expected_sz}B): {rel}", flush=True)
            continue
        dl_url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
        print(f"  downloading {rel} ({expected_sz / 1e6:.1f} MB)...", flush=True)
        tmp = out + ".part"
        subprocess.run(["curl", "-fSL", "--retry", "3", "-o", tmp, dl_url], check=True)
        actual_sz = os.path.getsize(tmp)
        if expected_sz > 0 and actual_sz != expected_sz:
            raise RuntimeError(f"size mismatch for {rel}: got {actual_sz}, expected {expected_sz}")
        os.replace(tmp, out)
    print(f"[{repo}] COMPLETE in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="Root models directory on NFS")
    ap.add_argument("--repo", nargs=2, action="append", metavar=("HF_REPO", "LOCAL_DIR"), required=True)
    args = ap.parse_args()
    for repo, local_name in args.repo:
        sync_repo(repo, os.path.join(args.dest, local_name))
    print("ALL_MODELS_SYNCED", flush=True)


if __name__ == "__main__":
    main()
