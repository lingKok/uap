"""analyze_unclamped_cap.py -- does a CAPPED probe (clamped at eps_max=.3) read lower-eps sat?
Files: ../results_unclamped_cap/unclamped_*.json (run with --eps_probe 0.3).
Compare P(max_t|u_t| > theta) for theta in {0.1, 0.2} with walk2 sat(theta),
and check sat(0.3) == P(|u_T|>0.3) (sanity: the capped run is a normal clamped run at .3).
"""
import glob, json
from collections import defaultdict
import numpy as np

def main():
    recs = {}
    for f in glob.glob("../results_unclamped_cap/unclamped_*.json"):
        d = json.load(open(f))
        recs[(d["surrogate"], round(float(d["lr"]), 3), int(d["seed"]))] = d
    if not recs:
        print("no results_unclamped_cap yet"); return
    W = {}
    for f in glob.glob("../results_walk2/walk2_*.json"):
        d = json.load(open(f))
        W[(d["surrogate"], round(float(d["lr"]), 3), round(float(d["eps"]), 3), int(d["seed"]))] = d["sat_final"]
    rows = defaultdict(list)
    for (s, lr, sd), d in sorted(recs.items()):
        for e in ("0.1", "0.2", "0.3"):
            o = W.get((s, lr, float(e), sd))
            if o is None:
                continue
            rows[(s, lr, e)].append((o, d["P_max_gt"].get(e), d["P_uT_gt"].get(e)))
    L = ["# CAPPED probe (--eps_probe 0.3) vs walk2 sat", ""]
    L.append("| surrogate | lr | theta | sat | P(max>theta) capped | P(|uT|>theta) |")
    L.append("|---|---|---|---|---|---|")
    bias = []
    for (s, lr, e), v in sorted(rows.items()):
        a = np.array(v, float)
        L.append(f"| {s} | {lr:g} | {e} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.3f} |")
        if e in ("0.1", "0.2"):
            bias += list(a[:,1] - a[:,0])
    b = np.array(bias, float)
    L.append("")
    L.append(f"- pooled MAE over theta in {{0.1,0.2}} (n={len(b)}): {np.abs(b).mean():.4f}; mean bias {b.mean():+.4f}")
    txt = "\n".join(L)
    open("UNCLAMPED_CAP_ANALYSIS.md", "w", encoding="utf-8").write(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
