#!/usr/bin/env python3
"""Deterministic research artifact scrubber, PII gate, and public GitHub publisher.

Clones or updates the clean public remote in --staging, copies verified paper/, data/,
results/, scrubbed scripts/, and scrubbed k8s/ manifests, verifies Python syntax and
ZERO PII/IP/internal-infra/secret hits, and optionally commits & pushes with --push.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

PII_PATTERNS = [
    ("private_ip", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|127\.0\.0\.1)\.\d{1,3}\b")),
    ("internal_domain", re.compile(r"<internal-domain>|local\.invalid", re.I)),
    ("internal_host", re.compile(r"\b(?:<gpu-node>|<node-2>|<node-3>|<cluster>)\b", re.I)),
    ("personal_loc", re.compile(r"<personal-city>|<personal-region>", re.I)),
    ("personal_email", re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|icloud|proton)\.[A-Za-z.]+", re.I)),
    ("secret_or_token", re.compile(r"\b(?:sk-[A-Za-z0-9]{10,}|gho_[A-Za-z0-9]+|gub-[A-Za-z0-9]+|inf://|<secret-store>|<internal-token>)\b", re.I)),
    ("private_path", re.compile(r"<home>|/Users/<user>|<nfs-mount>|pvc-[0-9a-f]{8}", re.I)),
    ("internal_ns", re.compile(r"<research-namespace>|<other-internal-ns>", re.I)),
]

EXCLUDE_SCRIPTS = {"overnight_queue.py"}


def scrub_python(txt: str) -> str:
    txt = txt.replace('"https://<internal-host>/v1"', 'os.environ.get("LOCAL_OPENAI_BASE", "http://localhost:8000/v1")')
    txt = txt.replace('"https://<internal-host>/v1/chat/completions"', 'os.environ.get("LOCAL_OPENAI_BASE", "http://localhost:8000/v1").rstrip("/") + "/chat/completions"')
    txt = txt.replace('"http://127.0.0.1:8646/v1"', 'os.environ.get("FRONTIER_OPENAI_BASE", "http://localhost:8646/v1")')
    txt = txt.replace("~/.config/internal/<token-file>", "~/.config/wsp-quantum/bridge_token")
    txt = txt.replace("<home>/projects/wsp-quantum/work", "./work")
    txt = txt.replace("<home>/projects/wsp-quantum", ".")
    txt = txt.replace("<nfs-mount>-output/inkling-oe-v2", "./external/inkling-oe-v2")
    txt = txt.replace("<nfs-mount>-output", "./external")
    txt = txt.replace("<internal-host>", "localhost:8000")
    txt = txt.replace("127.0.0.1:8646", "localhost:8646")
    txt = txt.replace("<research-namespace>", "wsp-experiments")
    txt = txt.replace("<other-internal-ns>", "wsp-experiments")
    return txt


def scrub_yaml(txt: str) -> str:
    txt = re.sub(r"kubernetes\.io/hostname:\s*<gpu-node>", "kubernetes.io/hostname: <gpu-node>", txt)
    txt = txt.replace("namespace: <research-namespace>", "namespace: wsp-experiments")
    txt = txt.replace("namespace: <other-internal-ns>", "namespace: wsp-experiments")
    return txt


def scrub_json(txt: str) -> str:
    txt = txt.replace("<home>/projects/wsp-quantum", ".")
    txt = txt.replace("<nfs-mount>-output", "./external")
    txt = txt.replace("/work/exported/", "./work/exported/")
    txt = txt.replace("<internal-host>", "localhost:8000")
    txt = txt.replace("127.0.0.1:8646", "localhost:8646")
    return txt


def scan_tree(root: str) -> tuple[int, list]:
    hits = []
    n_files = 0
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for fn in sorted(files):
            if fn.endswith(".safetensors"):
                hits.append((os.path.relpath(os.path.join(r, fn), root), "binary_weights", fn))
                continue
            n_files += 1
            p = os.path.join(r, fn)
            rel = os.path.relpath(p, root)
            txt = open(p, encoding="utf-8", errors="ignore").read()
            for pname, rx in PII_PATTERNS:
                for m in rx.finditer(txt):
                    lno = txt.count("\n", 0, m.start()) + 1
                    hits.append((f"{rel}:{lno}", pname, m.group(0)))
    return n_files, hits


def main():
    ap = argparse.ArgumentParser(description="Scrub, verify, and publish public research repo")
    ap.add_argument("--src", required=True, help="Local research workspace (e.g. <home>/projects/wsp-quantum)")
    ap.add_argument("--remote", required=True, help="GitHub OWNER/REPO (e.g. Mad-Deecent/wsp-quantum)")
    ap.add_argument("--staging", default="/tmp/wsp-quantum-public", help="Clean clone staging directory")
    ap.add_argument("--author-name", default="Brandon Williams")
    ap.add_argument("--author-email", default="btdeviant@users.noreply.github.com")
    ap.add_argument("--message", default="chore: update verified research results and preprint")
    ap.add_argument("--push", action="store_true", help="Commit and push to origin main (default is dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Run staging + scrub + PII audit without pushing")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    work = os.path.join(src, "work")
    dst = os.path.abspath(args.staging)

    if not os.path.exists(os.path.join(dst, ".git")):
        shutil.rmtree(dst, ignore_errors=True)
        subprocess.run(["gh", "repo", "clone", args.remote, dst], check=True)
    else:
        subprocess.run(["git", "-C", dst, "fetch", "origin"], check=True)
        subprocess.run(["git", "-C", dst, "reset", "--hard", "origin/main"], check=True)

    # 0. Sync README.md & META_NOTES.md (public-safe by construction; scrubbed defensively)
    for top_md in ("README.md", "META_NOTES.md"):
        rd_src = os.path.join(src, top_md)
        if os.path.exists(rd_src):
            open(os.path.join(dst, top_md), "w").write(scrub_python(open(rd_src).read()))

    # 1. Sync paper/ & data/
    for sub in ("paper", "data"):
        sp = os.path.join(src, sub)
        if os.path.isdir(sp):
            dp = os.path.join(dst, sub)
            shutil.rmtree(dp, ignore_errors=True)
            shutil.copytree(sp, dp)

    # 2. Sync & scrub scripts/ (repo root + scripts/ subdir)
    sc_dst = os.path.join(dst, "scripts")
    os.makedirs(sc_dst, exist_ok=True)
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".py") and fn not in EXCLUDE_SCRIPTS:
            open(os.path.join(sc_dst, fn), "w").write(scrub_python(open(os.path.join(src, fn)).read()))
    scripts_sub = os.path.join(src, "scripts")
    if os.path.isdir(scripts_sub):
        for fn in sorted(os.listdir(scripts_sub)):
            if fn.endswith(".py") and fn not in EXCLUDE_SCRIPTS:
                open(os.path.join(sc_dst, fn), "w").write(scrub_python(open(os.path.join(scripts_sub, fn)).read()))

    # 3. Sync & scrub k8s/
    if os.path.isdir(os.path.join(src, "k8s")):
        k8s_dst = os.path.join(dst, "k8s")
        os.makedirs(k8s_dst, exist_ok=True)
        for fn in sorted(os.listdir(os.path.join(src, "k8s"))):
            if fn.endswith(".yaml"):
                open(os.path.join(k8s_dst, fn), "w").write(scrub_yaml(open(os.path.join(src, "k8s", fn)).read()))

    # 4. Sync & scrub verified summary JSONs from work/stage*/
    res_dst = os.path.join(dst, "results")
    os.makedirs(res_dst, exist_ok=True)
    if os.path.isdir(work):
        for r, _dirs, files in os.walk(work):
            rel_dir = os.path.relpath(r, work)
            if not (rel_dir.startswith("stage") or rel_dir.startswith("spectral")):
                continue
            for fn in sorted(files):
                if fn.endswith(("summary.json", "trial_qwen4_tooled.json")):
                    out_name = f"{rel_dir.replace(os.sep, '_')}_{fn}"
                    open(os.path.join(res_dst, out_name), "w").write(scrub_json(open(os.path.join(r, fn)).read()))

    # 4b. Copy locally verified results/ exports (paper-cited records) alongside the work/ auto-export
    res_src = os.path.join(src, "results")
    if os.path.isdir(res_src):
        for fn in sorted(os.listdir(res_src)):
            if fn.endswith(".json"):
                open(os.path.join(res_dst, fn), "w").write(scrub_json(open(os.path.join(res_src, fn)).read()))

    # 5. Syntax-check every copied Python script (then remove __pycache__)
    for fn in sorted(os.listdir(sc_dst)):
        if fn.endswith(".py"):
            p = subprocess.run([sys.executable, "-m", "py_compile", os.path.join(sc_dst, fn)], capture_output=True, text=True)
            if p.returncode != 0:
                print(f"SYNTAX ERROR in {fn}:\n{p.stderr}", file=sys.stderr)
                sys.exit(2)
    shutil.rmtree(os.path.join(sc_dst, "__pycache__"), ignore_errors=True)

    # 6. Mandatory PII / IP / Internal-Infra / Secret gate
    n_files, hits = scan_tree(dst)
    print(f"[audit] scanned {n_files} files -> {len(hits)} PII/infra hits")
    if hits:
        for h in hits[:30]:
            print("  LEAK:", h, file=sys.stderr)
        sys.exit(3)

    st = subprocess.run(["git", "-C", dst, "status", "--short"], capture_output=True, text=True).stdout.strip()
    print("[git] pending changes:\n" + (st or "  (clean — no diff vs origin/main)"))

    if not args.push or args.dry_run:
        print("[done] dry-run PASSED (0 leaks, 0 syntax errors).")
        return
    if not st:
        print("[done] nothing new to push.")
        return

    subprocess.run(["git", "-C", dst, "config", "user.name", args.author_name], check=True)
    subprocess.run(["git", "-C", dst, "config", "user.email", args.author_email], check=True)
    subprocess.run(["git", "-C", dst, "add", "-A"], check=True)
    subprocess.run(["git", "-C", dst, "commit", "-m", args.message], check=True)
    subprocess.run(["git", "-C", dst, "push", "origin", "main"], check=True)
    ver = subprocess.run(
        ["gh", "api", f"repos/{args.remote}/commits/main", "--jq", '{sha: .sha[0:8], message: .commit.message}'],
        capture_output=True, text=True, check=True,
    )
    print("[verified remote HEAD]", ver.stdout.strip())


if __name__ == "__main__":
    main()
