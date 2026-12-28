"""analyze_screen50.py -- does sat(T=50) rank sat(T=200) across optimizers?

Inputs:
  ../results_screen50/*.json   (T=50 per-budget arms; methods[m][eps][target].sat_frac)
  archived T=200 sat: ../results_fewshot_sota (resnet50/...) and ../results_surr6 (convnext_tiny/...)
Output: printed table + SCREEN50_ANALYSIS.md
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    def rk(x):
        o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float); return r
    return float(np.corrcoef(rk(a), rk(b))[0, 1]) if len(a) > 2 else float("nan")

def load_sat(dirpath, pattern="*.json"):
    out = defaultdict(list)
    for f in glob.glob(os.path.join(dirpath, pattern)):
        d = json.load(open(f)); sur = d["surrogate"]; sd = d["seed"]
        for m, em in d.get("methods", {}).items():
            for eps, b in em.items():
                if sur in b:
                    out[(m, sur, float(eps))].append((sd, b[sur]["sat_frac"]))
    return out

def agg(rows, key):
    v = rows.get(key, [])
    return None if not v else float(np.mean([x[1] for x in v]))

def main():
    d_screen = sys.argv[1] if len(sys.argv) > 1 else "../results_screen50"
    short = load_sat(d_screen)
    if not short:
        print("no results_screen50 yet (dir empty)"); return
    arch = {}
    for dname in ("results_fewshot_sota", "results_surr6"):
        p = os.path.join("..", dname)
        if os.path.isdir(p):
            for k, v in load_sat(p).items():
                arch.setdefault(k, []).extend(v)

    rows = []
    for (m, sur, eps) in sorted(short):
        s50 = agg(short, (m, sur, eps)); s200 = agg(arch, (m, sur, eps))
        if s200 is None: continue
        rows.append((m, sur, eps, s50, s200))
    if not rows:
        print("no matched cells"); return
    a = np.array([r[3] for r in rows]); b = np.array([r[4] for r in rows])
    L = ["# 50-step screen across optimizers", ""]
    L.append(f"cells: {len(rows)}  (optimizer x surrogate x eps)")
    L.append(f"pooled: spearman(sat50, sat200) = {spearman(a,b):.3f}  pearson = {np.corrcoef(a,b)[0,1]:.3f}")
    A = np.c_[a, np.ones_like(a)]; coef = np.linalg.lstsq(A, b, rcond=None)[0]
    L.append(f"linear fit sat200 = {coef[0]:.3f}*sat50 + {coef[1]:.3f};  MAE = {np.abs(A@coef-b).mean():.3f}")
    L.append(""); L.append("## per optimizer")
    L.append(""); L.append("| method | n | spearman | pearson | MAE(sat50->sat200, global fit) |")
    L.append("|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows: by[r[0]].append(r)
    for m, rr in sorted(by.items()):
        x = np.array([t[3] for t in rr]); y = np.array([t[4] for t in rr])
        L.append(f"| {m} | {len(rr)} | {spearman(x,y):.3f} | {np.corrcoef(x,y)[0,1]:.3f} | {np.abs(coef[0]*x+coef[1]-y).mean():.3f} |")
    L.append(""); L.append("## cells"); L.append("")
    L.append("| method | surrogate | eps | sat50 | sat200 |"); L.append("|---|---|---|---|---|")
    for m, sur, eps, s50, s200 in rows:
        L.append(f"| {m} | {sur} | {eps} | {s50:.3f} | {s200:.3f} |")
    txt = "\n".join(L)
    open("SCREEN50_ANALYSIS.md", "w", encoding="utf-8").write(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
