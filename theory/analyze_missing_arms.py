#!/usr/bin/env python
"""analyze_missing_arms.py -- read results_missing_arms/*.json and report the
two arms the reviewers asked for (warm-start-finetune; scale-up at lr=0.05).

Usage:  python theory/analyze_missing_arms.py [--dir results_missing_arms]
Writes a markdown table to stdout (and optional --md).
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = ("0.1", "0.2", "0.3")


def bb(blk, surr):
    vals = [blk[t]["fr_all"] for t in blk if t != surr]
    return float(np.mean(vals)) * 100 if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "results_missing_arms"))
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    js = sorted(glob.glob(os.path.join(a.dir, "*.json")))
    rows = defaultdict(list)   # (arm, eps) -> list of per-run values
    paired = defaultdict(list)  # (armA, armB, eps) -> per-run difference
    skipped = 0
    for f in js:
        j = json.load(open(f))
        surr = j["surrogate"]
        m = j.get("methods", {})
        for e in EPS:
            vals = {k: bb(v[e], surr) for k, v in m.items() if e in v}
            need = ("reuse_lws", "warmft_lws", "direct")
            if not all(k in vals for k in need):
                skipped += 1
                continue
            rows[("reuse_lws", e)].append(vals["reuse_lws"])
            rows[("warmft_lws", e)].append(vals["warmft_lws"])
            rows[("direct", e)].append(vals["direct"])
            paired[("warmft_lws", "direct", e)].append(vals["warmft_lws"] - vals["direct"])
            paired[("warmft_lws", "reuse_lws", e)].append(vals["warmft_lws"] - vals["reuse_lws"])
            paired[("reuse_lws", "direct", e)].append(vals["reuse_lws"] - vals["direct"])
            if "reuse_lws_lr05" in vals:
                rows[("reuse_lws_lr05", e)].append(vals["reuse_lws_lr05"])
            if "direct_lr0.05" in vals and "reuse_lws_lr05" in vals:
                paired[("reuse_lws_lr05", "direct_lr0.05", e)].append(
                    vals["reuse_lws_lr05"] - vals["direct_lr0.05"])
                paired[("reuse_lws_lr05", "direct", e)].append(
                    vals["reuse_lws_lr05"] - vals["direct"])

    L = []
    P = L.append
    P("# missing-arms analysis\n")
    P(f"- json files: {len(js)} (skipped cells without reusable methods: {skipped})")
    if not rows:
        P("no usable runs yet")
    else:
        P("\n## mean FR per arm (mean over runs)\n")
        P("| arm | eps=0.1 | 0.2 | 0.3 | n |")
        P("|---|---|---|---|---|")
        for arm in ("direct", "reuse_lws", "warmft_lws", "reuse_lws_lr05"):
            cells, n = [], 0
            for e in EPS:
                v = rows.get((arm, e), [])
                cells.append("–" if not v else f"{np.mean(v):.1f}±{np.std(v):.1f}")
                n = max(n, len(v))
            P(f"| {arm} | " + " | ".join(cells) + f" | {n} |")

        P("\n## paired differences (pp), mean±sd over runs\n")
        P("| A − B | eps=0.1 | 0.2 | 0.3 | n |")
        P("|---|---|---|---|---|")
        for (A, B) in (("warmft_lws", "direct"), ("warmft_lws", "reuse_lws"),
                       ("reuse_lws", "direct"), ("reuse_lws_lr05", "direct_lr0.05"),
                       ("reuse_lws_lr05", "direct")):
            cells, n = [], 0
            for e in EPS:
                v = paired.get((A, B, e), [])
                cells.append("–" if not v else f"{np.mean(v):+.1f}±{np.std(v):.1f}")
                n = max(n, len(v))
            P(f"| {A} − {B} | " + " | ".join(cells) + f" | {n} |")
        P("\n(sd is across runs, not a CI; with 18 runs a paired t on these differences "
          "is the test to quote in the paper.)")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
