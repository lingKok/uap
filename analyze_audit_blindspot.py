#!/usr/bin/env python
"""
Defender-side "audit blind-spot" analysis.

Motivation (CCS re-scoping): a robustness evaluation is only as complete as the
budgets it samples. The budget-coupled workflow (train and test at one radius)
is the default in UAP practice. Here we quantify, from the *already-shipped*
few-shot result JSONs, the exposure a defender would MISS at a larger budget by
only auditing at a smaller one -- and whether the scale-up primitive reveals it
from a single training run.

Definitions
-----------
For an optimizer O and a target budget eps:
  blindspot(O, eps) = FR[scale-up(O)](eps) - FR[direct(O)](eps_w_audit)
where eps_w_audit is the (small) budget a budget-coupled defender audits at.
Concretely we report the gap between the exposure a single scale-up run reveals
at eps=0.2/0.3 and the exposure a budget-coupled defender sees at eps=0.1 (their
only audited point). All values are black-box mean FR, excluding the surrogate
itself, averaged over the surrogate x seed grid (matching make_tables.py).

This script reads the same JSONs make_tables.py reads; it adds no new runs.
"""
import json
import glob
import os
import numpy as np
from pathlib import Path

SOTA_DIR = "results_fewshot_sota"
SURR6_DIR = "results_surr6"
AUDIT_EPS = "0.1"          # the budget a budget-coupled defender audits at
REPORT_EPS = ["0.2", "0.3"]  # the budgets where exposure is revealed

# method labels: scale-up arm vs the budget-coupled reference
SCALEUP = "reuse_lws"      # scale-up SGD (the paper's scale-up primitive)
DIRECT = "direct"          # per-budget SGD (budget-coupled reference)


def load_grid(directory):
    """Return {(surrogate, seed): data} over all JSONs in directory."""
    files = glob.glob(os.path.join(directory, "*.json"))
    out = {}
    for f in files:
        d = json.load(open(f))
        out[(d["surrogate"], d["seed"])] = d
    return out


def blackbox_mean(data, method, eps, surrogate):
    """Black-box mean FR at budget eps, excluding the surrogate itself."""
    targets = data["methods"][method][eps]
    vals = [targets[t]["fr_all"] for t in targets if t != surrogate]
    return float(np.mean(vals))


def main():
    grids = {"3-surrogate": load_grid(SOTA_DIR)}
    if os.path.isdir(SURR6_DIR) and glob.glob(os.path.join(SURR6_DIR, "*.json")):
        grids["6-surrogate"] = load_grid(SURR6_DIR)

    for label, data in grids.items():
        surrogates = sorted({k[0] for k in data})
        seeds = sorted({k[1] for k in data})
        print(f"\n===== {label} pool ({len(surrogates)} surrogates x {len(seeds)} seeds) =====")
        print(f"surrogates: {surrogates}")

        # What a budget-coupled defender sees at the audit budget:
        audit_direct = np.mean([blackbox_mean(data[(s, sd)], DIRECT, AUDIT_EPS, s)
                                for s in surrogates for sd in seeds])
        # What scale-up reveals at the same audit budget (one training run):
        audit_scaleup = np.mean([blackbox_mean(data[(s, sd)], SCALEUP, AUDIT_EPS, s)
                                 for s in surrogates for sd in seeds])

        print(f"\naudit budget eps={AUDIT_EPS}:")
        print(f"  budget-coupled direct FR  = {audit_direct:.3f}")
        print(f"  scale-up (1 run) FR       = {audit_scaleup:.3f}")
        print(f"  already-revealed gap      = {100*(audit_scaleup-audit_direct):+.1f} pp")

        for eps in REPORT_EPS:
            # exposure at the larger budget, as revealed by scale-up (1 run):
            reveal = np.mean([blackbox_mean(data[(s, sd)], SCALEUP, eps, s)
                              for s in surrogates for sd in seeds])
            # what budget-coupled retraining at that budget finds:
            retrain = np.mean([blackbox_mean(data[(s, sd)], DIRECT, eps, s)
                               for s in surrogates for sd in seeds])
            # blind-spot = exposure a defender auditing only at eps_w MISSES:
            blindspot = reveal - audit_direct
            print(f"\nexposure at eps={eps}:")
            print(f"  scale-up (1 run) reveals  = {reveal:.3f}")
            print(f"  budget-coupled retrain    = {retrain:.3f}")
            print(f"  blind-spot vs eps={AUDIT_EPS} audit = {100*blindspot:+.1f} pp")

    print("\nNOTE: no new runs; computed from shipped JSONs via make_tables-equivalent means.")


if __name__ == "__main__":
    main()
