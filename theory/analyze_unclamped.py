"""analyze_unclamped.py -- does the oversized-budget (no-clamp) probe predict sat(eps)?
Compares P(max_t |u_t| > eps) and P(|u_T| > eps) from results_unclamped with the
observed sat(T=200) from results_walk2 (same surrogate/lr/eps/seed).
Handles both lr values and 6 surrogates (new files carry `_lr{lr:g}` in the name;
old 6 files do not -- the lr is read from inside the JSON either way).
"""
import glob, json
from collections import defaultdict
import numpy as np


def load_unclamped():
    out = {}
    for f in sorted(glob.glob("../results_unclamped/unclamped_*.json")):
        d = json.load(open(f))
        out[(d["surrogate"], round(float(d["lr"]), 3), int(d["seed"]))] = d
    return out


def load_walk2_sat():
    obs = {}
    for f in glob.glob("../results_walk2/walk2_*.json"):
        d = json.load(open(f))
        obs[(d["surrogate"], round(float(d["lr"]), 3), round(float(d["eps"]), 3),
             int(d["seed"]))] = d["sat_final"]
    return obs


def main():
    U = load_unclamped()
    if not U:
        print("no results_unclamped yet"); return
    W = load_walk2_sat()
    epsg = ["0.1", "0.2", "0.3"]
    rows = []
    for (s, lr, sd), d in sorted(U.items()):
        for e in epsg:
            o = W.get((s, lr, float(e), sd))
            if o is None:
                continue
            rows.append((s, lr, e, sd, o, d["P_max_gt"].get(e), d["P_uT_gt"].get(e)))
    L = ["# N1 unclamped/oversized-budget probe vs sat(T=200) [results_walk2]", ""]
    L.append("| surrogate | lr | eps | observed sat | P(max>eps) | P(|uT|>eps) |")
    L.append("|---|---|---|---|---|---|")
    by = defaultdict(list)
    for s, lr, e, sd, o, pm, pu in rows:
        by[(s, lr, e)].append((o, pm, pu))
    for (s, lr, e), v in sorted(by.items()):
        a = np.array(v, float)
        L.append(f"| {s} | {lr:g} | {e} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.3f} |")
    L.append("")
    ob = np.array([r[4] for r in rows], float)
    pm = np.array([r[5] for r in rows], float)
    pu = np.array([r[6] for r in rows], float)
    m = np.isfinite(pm) & np.isfinite(ob)
    L.append(f"- pooled n={m.sum()}: MAE(P_max vs sat) = {np.abs(pm[m]-ob[m]).mean():.4f}, "
             f"corr = {np.corrcoef(pm[m], ob[m])[0,1]:.4f}")
    m2 = np.isfinite(pu) & np.isfinite(ob)
    L.append(f"- pooled n={m2.sum()}: MAE(P_uT vs sat) = {np.abs(pu[m2]-ob[m2]).mean():.4f}, "
             f"corr = {np.corrcoef(pu[m2], ob[m2])[0,1]:.4f}")
    for lr in sorted(set(r[1] for r in rows)):
        mm = np.array([r[1] == lr for r in rows]) & m
        if mm.sum():
            L.append(f"- lr={lr:g}: n={mm.sum()} MAE={np.abs(pm[mm]-ob[mm]).mean():.4f} "
                     f"corr={np.corrcoef(pm[mm], ob[mm])[0,1]:.4f}")
    txt = "\n".join(L)
    open("UNCLAMPED_ANALYSIS.md", "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
