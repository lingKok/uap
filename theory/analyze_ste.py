"""analyze_ste.py -- V2: does straight-through gradient close the cross-budget bias?"""
import glob, json
from collections import defaultdict
import numpy as np

def main():
    recs = [json.load(open(f)) for f in glob.glob("../results_ste/ste_*.json")]
    if not recs:
        print("no results_ste yet"); return
    g = defaultdict(dict)
    for r in recs:
        g[(r["surrogate"], round(float(r["theta"]), 3), r["mode"])][r["seed"]] = r
    L = ["# V2 STE test: clamp vs straight-through gradient", ""]
    L.append("| surrogate | theta | sat(clamp) | Pmax(clamp) | sat(ste) | Pmax(ste) | bias clamp | bias ste |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (s, th) in sorted(set((k[0], k[1]) for k in g)):
        c = g.get((s, th, "clamp"), {}); st = g.get((s, th, "ste"), {})
        if not c or not st: continue
        sc = np.mean([v["sat_T"] for v in c.values()])
        pc = np.mean([v["P_max_gt_theta"] for v in c.values()])
        ss = np.mean([v["sat_T"] for v in st.values()])
        ps = np.mean([v["P_max_gt_theta"] for v in st.values()])
        L.append(f"| {s} | {th:g} | {sc:.3f} | {pc:.3f} | {ss:.3f} | {ps:.3f} | {pc-sc:+.3f} | {ps-ss:+.3f} |")
    txt = "\n".join(L)
    open("STE_ANALYSIS.md", "w", encoding="utf-8").write(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
