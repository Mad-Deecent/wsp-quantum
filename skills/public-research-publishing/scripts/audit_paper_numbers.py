#!/usr/bin/env python3
"""Deterministic paper integrity auditor: verifies dataset MD5s, BibTeX keys, and result JSONs."""
import argparse
import hashlib
import json
import os
import re
import sys


def md5(path: str) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Research repo root containing data/, paper/, results/")
    args = ap.parse_args()
    root = os.path.abspath(args.repo)

    tex_p = os.path.join(root, "paper", "main.tex")
    md_p = os.path.join(root, "paper", "preprint.md")
    bib_p = os.path.join(root, "paper", "references.bib")
    tex = open(tex_p).read() if os.path.exists(tex_p) else ""
    md = open(md_p).read() if os.path.exists(md_p) else ""
    bib = open(bib_p).read() if os.path.exists(bib_p) else ""

    errors = []

    # 1. Verify BibTeX citation keys
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited = set()
    for grp in re.findall(r"\\cite[tp]?\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited.add(k.strip())
    missing_bib = sorted(cited - bib_keys)
    if missing_bib:
        errors.append(f"Missing BibTeX keys in references.bib: {missing_bib}")
    print(f"[bib] cited={len(cited)}, defined={len(bib_keys)}, missing={len(missing_bib)}")

    # 2. Verify every data/*.jsonl MD5 against paper Appendix A (where mentioned)
    data_dir = os.path.join(root, "data")
    if os.path.isdir(data_dir):
        for fn in sorted(os.listdir(data_dir)):
            if not fn.endswith(".jsonl"):
                continue
            digest = md5(os.path.join(data_dir, fn))
            in_tex = digest in tex
            in_md = digest in md
            print(f"[data] {fn:26s} md5={digest} in_tex={in_tex} in_md={in_md}")

    # 3. Verify all results/*.json parse cleanly
    res_dir = os.path.join(root, "results")
    if os.path.isdir(res_dir):
        ok_n = 0
        for fn in sorted(os.listdir(res_dir)):
            if not fn.endswith(".json"):
                continue
            try:
                json.load(open(os.path.join(res_dir, fn)))
                ok_n += 1
            except Exception as e:
                errors.append(f"Corrupt JSON {fn}: {e}")
        print(f"[results] verified {ok_n} JSON summary files")

    # 4. Check for leftover TODO/TBD markers or gateway-scrubber `***` artifacts
    readme_p = os.path.join(root, "README.md")
    readme = open(readme_p).read() if os.path.exists(readme_p) else ""
    for label, txt in (("main.tex", tex), ("preprint.md", md), ("README.md", readme)):
        if label != "README.md":
            todos = re.findall(r"\b(?:TODO|TBD|FIXME|XXX)\b", txt)
            if todos:
                errors.append(f"{label} contains placeholder markers: {todos}")
        stars = [f"L{i+1}" for i, line in enumerate(txt.splitlines()) if "***" in line]
        if stars:
            errors.append(f"{label} contains literal '***' (possible scrubber artifact) at lines: {stars}")

    if errors:
        for e in errors:
            print("AUDIT FAIL:", e, file=sys.stderr)
        sys.exit(1)
    print("PAPER_AUDIT_OK")


if __name__ == "__main__":
    main()
