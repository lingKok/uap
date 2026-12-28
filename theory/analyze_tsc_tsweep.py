"""analyze_tsc_tsweep.py -- TSC per-budget T-sweep vs direct T-sweep.
Reads ../results_tsc_tsweep (TSC tsc{T}_{S}) and ../results_tsweep (direct/lws).
Writes ../theory/TSC_TSWEEP_ANALYSIS.md unless --no-write.
"""
import glob, json, re
from collections import defaultdict
import numpy as np

def load(dirpath, arm, pat):
    rows = defaultdict(list)
    for f in glob.glob(f"{dirpath}/*.json"):
        d = json.load(open(f)); sur = d["surrogate"]; seed = d["seed"]
        m = re.search(pat, f.split("/")[-1].split("\\")[-1])
        if not m: continue
        T = int(m.group(1))
        if arm not in d["methods"]: continue
        for eps, b in d["methods"][arm].items():
            sat = b[sur]["sat_frac"]
            tg = [t for t in b if t != sur]
            fr = 100.0 * float(np.mean([b[t]["fr_all"] for t in tg]))
            rows[(sur, T, float(eps))].append((seed, sat, fr))
    return rows

tsc = load("../results_tsc_tsweep", "tsc", r"tsc(\d+)_")
direct = load("../results_tsweep", "direct", r"tsweep(\d+)_")
lws = load("../results_tsweep", "reuse_lws", r"tsweep(\d+)_")
surs = ["resnet50", "convnext_tiny"]; Ts = [200, 400, 800]; epsl = [0.1, 0.2, 0.3]

def agg(rows, key):
    v = rows.get(key, [])
    if not v: return None
    sat = np.array([x[1] for x in v]); fr = np.array([x[2] for x in v])
    return dict(n=len(v), sat=sat.mean(), sat_sd=sat.std(ddof=1) if len(v)>1 else 0,
                fr=fr.mean(), fr_sd=fr.std(ddof=1) if len(v)>1 else 0)

L = ["# TSC per-budget T-sweep (results_tsc_tsweep, 18 json) vs direct T-sweep"]
L.append("")
L.append("TSC per-budget arm, T in {200,400,800}, 2 surrogates x 3 seeds x eps {0.1,0.2,0.3}.")
L.append("`FR` = mean fr_all over black-box targets (exclude surrogate), 3-seed mean+-sd.");
L.append("")
L.append("## 1. TSC per-budget: sat and FR by T")
L.append("")
L.append("| surrogate | eps | sat 200 | sat 400 | sat 800 | FR 200 | FR 400 | FR 800 |")
L.append("|---|---|---|---|---|---|---|---|")
for s in surs:
    for e in epsl:
        a = [agg(tsc, (s, T, e)) for T in Ts]
        L.append(f"| {s} | {e} | " + " | ".join(f"{x['sat']:.3f}±{x['sat_sd']:.3f}" for x in a) + " | "
                 + " | ".join(f"{x['fr']:.1f}±{x['fr_sd']:.1f}" for x in a) + " |")
L.append("")
L.append("## 2. endpoint change T200 -> T800 (TSC)")
L.append("")
L.append("| surrogate | eps | d sat | d FR (pp) |")
L.append("|---|---|---|---|")
for s in surs:
    for e in epsl:
        a = agg(tsc, (s, 200, e)); b = agg(tsc, (s, 800, e))
        L.append(f"| {s} | {e} | {b['sat']-a['sat']:+.3f} | {b['fr']-a['fr']:+.1f} |")
L.append("")
L.append("## 3. direct (Adam, lr .01) for comparison (results_tsweep)")
L.append("")
L.append("| surrogate | eps | sat 200 | sat 800 | FR 200 | FR 800 | dFR |")
L.append("|---|---|---|---|---|---|---|")
for s in surs:
    for e in epsl:
        a = agg(direct, (s, 200, e)); b = agg(direct, (s, 800, e))
        L.append(f"| {s} | {e} | {a['sat']:.3f} | {b['sat']:.3f} | {a['fr']:.1f} | {b['fr']:.1f} | {b['fr']-a['fr']:+.1f} |")
L.append("")
txt = "\n".join(L)
open("TSC_TSWEEP_ANALYSIS.md", "w", encoding="utf-8").write(txt + "\n")
print(txt)
