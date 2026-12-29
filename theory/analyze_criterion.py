#!/usr/bin/env python
"""analyze_criterion.py -- recompute the two-factor criterion's headline counts.

Produces every number quoted in Sec. 5 ("106/108", "100/108", the named
exceptions, the pre-registered 0.02 count, the run-level contingency) straight
from the result JSONs, at both aggregation levels:
  * unit = one (optimizer, surrogate, budget) cell, averaged over 3 seeds -> 108
  * unit = one (optimizer, surrogate, budget, seed) run                  -> 324

Usage:  python theory/analyze_criterion.py [--json out.json]
Writes nothing by default except stdout; with --json also writes the counts.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import math

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = (0.1, 0.2, 0.3)
SEEDS = (42, 1342, 2342)
FLOOR = 1.2
SPECS = [("uap2017", "uap2017", "UAP'17"),
         ("ffa", "ffa", "FFA"),
         ("ssa_energy", "ssa_energy", "GDUAP"),
         ("dmuap", "dmuap", "DM-UAP"),
         ("lws", "direct", "SGD"),
         ("tsc", "tsc", "TSC-UAP")]


def load(d):
    out = {}
    for f in glob.glob(os.path.join(ROOT, d, "*.json")):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if j.get("seed") not in SEEDS:
            continue
        out[(j["surrogate"], j["seed"])] = j
    return out


def bb(blk, surr):
    vals = [blk[t]["fr_all"] for t in blk if t != surr]
    return float(np.mean(vals)) * 100 if vals else float("nan")


def build_cells():
    su, pb = {}, {}
    for d in ("results_fewshot_sota", "results_scaleup_opt", "results_surr6"):
        for k, j in load(d).items():
            su.setdefault(k, {"surrogate": j["surrogate"], "methods": {}})
            for m, v in j.get("methods", {}).items():
                su[k]["methods"].setdefault(m, v)
            if d != "results_scaleup_opt":
                pb[k] = j
    cells = []
    for opt, pbm, label in SPECS:
        for e in EPS:
            for k in sorted(set(su) & set(pb)):
                a, b = su[k], pb[k]
                sa = a["methods"].get(f"reuse_{opt}", {}).get(str(e))
                sb = b["methods"].get(pbm, {}).get(str(e))
                if not sa or not sb:
                    continue
                surr, seed = k
                cells.append(dict(opt=opt, label=label, surr=surr, seed=seed, eps=e,
                                  delta=bb(sa, surr) - bb(sb, surr),
                                  deficit=sa[surr]["sat_frac"] - sb[surr]["sat_frac"]))
    return cells


def counts(cells, theta):
    """Return the four quadrants of the 3-seed-mean (or run-level) table."""
    viol, conv = [], []
    for c in cells:
        gain = c["delta"] > FLOOR
        big = c["deficit"] > theta
        if gain and not big:
            viol.append(c)      # gained beyond floor without the deficit
        if big and c["delta"] < -FLOOR:
            conv.append(c)      # had the deficit and still lost beyond floor
    return dict(n=len(cells), viol=viol, conv=conv,
                both=len(cells) - len(viol) - len(conv))


def agg_seed_mean(cells):
    by = defaultdict(list)
    for c in cells:
        by[(c["opt"], c["surr"], c["eps"])].append(c)
    out = []
    for (opt, surr, eps), cs in by.items():
        out.append(dict(opt=opt, label=cs[0]["label"], surr=surr, eps=eps,
                        delta=float(np.mean([c["delta"] for c in cs])),
                        deficit=float(np.mean([c["deficit"] for c in cs]))))
    return out


def fmt(c):
    return f"{c['label']:7s} {c['surr']:14s} eps={c['eps']}  d={c['delta']:+6.2f}  def={c['deficit']:.3f}"


def main():
    cells = build_cells()
    mean108 = agg_seed_mean(cells)
    out = {}
    print(f"run-level cells: {len(cells)}   seed-mean cells: {len(mean108)}")
    for theta in (0.02, 0.05, 0.08, 0.10):
        for name, cs in (("108", mean108), ("324", cells)):
            q = counts(cs, theta)
            key = f"theta{theta:.2f}_{name}"
            out[key] = dict(n=q["n"], violations=len(q["viol"]),
                            converse=len(q["conv"]), both=q["both"])
            print(f"theta={theta:.2f}  {name}: viol={len(q['viol'])} conv={len(q['conv'])} "
                  f"both={q['both']}/{q['n']}")
            if theta == 0.05 and name == "108":
                for c in q["viol"]:
                    print("   viol:", fmt(c))
                for c in q["conv"]:
                    print("   conv:", fmt(c))
            if theta == 0.02 and name == "108":
                for c in q["conv"]:
                    print("   conv@0.02:", fmt(c))
    # rank correlation of Delta with the deficit over the 108 cells
    dl = np.array([c["delta"] for c in mean108]); de = np.array([c["deficit"] for c in mean108])
    r = float(np.corrcoef(de, dl)[0, 1])
    rk = lambda a: np.argsort(np.argsort(a)).astype(float)
    rho = float(np.corrcoef(rk(de), rk(dl))[0, 1])
    out["corr"] = dict(n=int(len(mean108)), pearson=round(r, 3), spearman=round(rho, 3),
                       t=round(r * math.sqrt((len(dl) - 2) / (1 - r * r)), 1))
    print(f"corr n={len(mean108)} pearson={r:.3f} spearman={rho:.3f}")
    q = counts(mean108, 0.05)
    out["exceptions_005_108"] = [dict(label=c["label"], surr=c["surr"], eps=c["eps"],
                                      delta=round(c["delta"], 2), deficit=round(c["deficit"], 3))
                                 for c in q["viol"] + q["conv"]]
    # target-pool check: drop the one surrogate whose run averages five targets
    mean90 = [c for c in mean108 if c["surr"] != "convnext_tiny"]
    for theta in (0.05, 0.02):
        q90 = counts(mean90, theta)
        out[f"theta{theta:.2f}_90_excl_convnext"] = dict(
            n=q90["n"], violations=len(q90["viol"]), converse=len(q90["conv"]),
            both=q90["both"])
        print(f"theta={theta:.2f} 90 (excl convnext): viol={len(q90['viol'])} "
              f"conv={len(q90['conv'])} both={q90['both']}/{q90['n']}")
    q324 = counts(cells, 0.05)
    out["viol_005_324_by_opt"] = defaultdict(int)
    for c in q324["viol"]:
        out["viol_005_324_by_opt"][c["opt"]] += 1
    out["viol_005_324_by_opt"] = dict(out["viol_005_324_by_opt"])
    print("run-level violators by optimizer:", out["viol_005_324_by_opt"])

    if "--json" in sys.argv:
        p = sys.argv[sys.argv.index("--json") + 1]
        json.dump(out, open(p, "w"), indent=1)
        print("wrote", p)


if __name__ == "__main__":
    main()
