"""analyze_cross_budget.py -- N2: train at a, deploy at b (rescale+clip), a in {.05,.1,.2,.3}, b in {.1,.2,.3}."""
import glob, json
from collections import defaultdict
import numpy as np

def main():
    recs = [json.load(open(f)) for f in sorted(glob.glob("../results_cross_budget/cross_*.json"))]
    if not recs:
        print("no results_cross_budget yet"); return
    as_ = recs[0]["train_eps"]; bs = recs[0]["deploy_eps"]
    keys = [f"{a:g}->{b:g}" for a in as_ for b in bs]
    bb = defaultdict(list); sat = defaultdict(list)
    for r in recs:
        for k in keys:
            bb[(r["surrogate"], k)].append(r["bb"][k])
            sat[(r["surrogate"], k)].append(r["sat"][k])
    surs = sorted(set(r["surrogate"] for r in recs))
    L = ["# N2 cross-budget matrix (train a -> rescale+clip to b), direct/Adam .01", ""]
    for s in surs:
        L.append(f"## {s}: black-box FR (%) mean+-sd over seeds"); L.append("")
        L.append("| train a \\ deploy b | " + " | ".join(f"b={b:g}" for b in bs) + " | mean_b | min_b |")
        L.append("|---|" + "---|" * (len(bs) + 2))
        for a in as_:
            vals = [np.array(bb[(s, f"{a:g}->{b:g}")]) * 100 for b in bs]
            cells = " | ".join(f"{v.mean():.1f}±{v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}" for v in vals)
            mins = min(v.mean() for v in vals); means = np.mean([v.mean() for v in vals])
            L.append(f"| a={a:g} | {cells} | {means:.1f} | {mins:.1f} |")
        L.append("")
        L.append(f"saturation sat(delta_b, b):")
        L.append("")
        L.append("| train a \\ deploy b | " + " | ".join(f"b={b:g}" for b in bs) + " |")
        L.append("|---|" + "---|" * len(bs))
        for a in as_:
            cells = " | ".join(f"{np.mean(sat[(s, f'{a:g}->{b:g}')]):.3f}" for b in bs)
            L.append(f"| a={a:g} | {cells} |")
        L.append("")
    txt = "\n".join(L)
    open("CROSS_BUDGET_ANALYSIS.md", "w", encoding="utf-8").write(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
