#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_walk2.py -- aggregate the 108-cell walk2 trajectory dump.

Reads results_walk2/walk2_*.json + .npz, prints/writes:
  * integrity checks (counts, hit==sat, seed-level sat vs shipped)
  * Q1 displacement: sat path, tau, overshoot, survivor |u|, snapshot motion
  * Q2 Adam step scale: ratio_T (survivors), active-ratio path, decay
  * Q3 sign flips: flips per active step (hit / survivor), lr comparison
  * per (surrogate, lr, eps) seed summary table

Usage: python analyze_walk2.py --dir ../results_walk2 --md WALK2_ANALYSIS.md
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def parse_name(fn):
    m = re.match(r"walk2_(.+)_lr([0-9.]+)_eps([0-9.]+)_seed(\d+)\.(json|npz)$", os.path.basename(fn))
    if not m:
        return None
    return dict(surrogate=m.group(1), lr=float(m.group(2)), eps=float(m.group(3)), seed=int(m.group(4)))


def stats(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    if xs.size == 0:
        return None
    return dict(n=int(xs.size), mean=float(xs.mean()), sd=float(xs.std(ddof=1)) if xs.size > 1 else 0.0,
                min=float(xs.min()), max=float(xs.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(os.path.join(os.path.dirname(__file__), "..", "results_walk2")))
    ap.add_argument("--md", default="")
    ap.add_argument("--shipped", default=str(os.path.join(os.path.dirname(__file__), "..", "results_fewshot_sota")))
    a = ap.parse_args()

    js = sorted(glob.glob(os.path.join(a.dir, "walk2_*.json")))
    cell = {}
    for f in js:
        p = parse_name(f)
        d = json.load(open(f))
        cell[(p["surrogate"], p["lr"], p["eps"], p["seed"])] = (p, d)

    lines = []
    P = lines.append
    P("# walk2 analysis (108 cells: 6 surrogates x 3 seeds x 2 lr x 3 eps)\n")
    P(f"- json files found: {len(js)}")
    surs = sorted({k[0] for k in cell})
    P(f"- surrogates: {surs}")
    per = defaultdict(int)
    for k in cell:
        per[(k[0], k[1], k[2])] += 1
    P(f"- (surrogate,lr,eps) cells: {len(per)}; seeds per cell: min {min(per.values())} max {max(per.values())}\n")

    # ---------------- integrity -------------------------------------------
    P("## 0. Integrity\n")
    hit_sat = [abs(d["hit_frac"] - d["sat_final"]) for (_, d) in cell.values()]
    P(f"- max |hit_frac - sat_final| = {max(hit_sat):.2e} (should be ~0)")
    deadfrac = [d["dead"]["frac"] for (_, d) in cell.values()]
    st = stats(deadfrac)
    P(f"- dead-coordinate fraction (|u_T|==0 & 0 flips): mean {st['mean']:.4f} sd {st['sd']:.4f} "
      f"range [{st['min']:.4f}, {st['max']:.4f}]")
    # shipped sanity for seed-level sat (resnet50, lr .01, eps .1, seed 42)
    shipped = {}
    for f in glob.glob(os.path.join(a.shipped, "results_fewshot_sota_imagenet_*_seed*.json")):
        d = json.load(open(f))
        seeded = d.get("seed")
        sur = d.get("surrogate")
        for eps in ("0.1", "0.2", "0.3"):
            try:
                shipped[(sur, seeded, float(eps))] = d["methods"]["direct"][eps][sur]["sat_frac"]
            except Exception:
                pass
    diffs = []
    for (sur, lr, eps, seed), (p, d) in cell.items():
        if abs(lr - 0.01) < 1e-9:
            ref = shipped.get((sur, seed, eps))
            if ref is not None:
                diffs.append((abs(d["sat_final"] - ref), sur, eps, seed, d["sat_final"], ref))
    if diffs:
        diffs.sort(reverse=True)
        P(f"- seed-level sat_final vs shipped results_fewshot_sota (lr=.01, n={len(diffs)}): "
          f"median |diff| {np.median([x[0] for x in diffs]):.4f}, max {diffs[0][0]:.4f} "
          f"({diffs[0][1]} eps={diffs[0][2]} seed={diffs[0][3]}: {diffs[0][4]:.4f} vs {diffs[0][5]:.4f})")
    P("")

    # ---------------- load per-coordinate arrays --------------------------
    rows = []
    for (sur, lr, eps, seed), (p, d) in sorted(cell.items()):
        z = np.load(os.path.join(a.dir, os.path.basename(
            [f for f in [f"walk2_{sur}_lr{lr:g}_eps{eps:g}_seed{seed}.npz"]][0]))) \
            if False else None
        npz = os.path.join(a.dir, f"walk2_{sur}_lr{lr:g}_eps{eps:g}_seed{seed}.npz")
        z = np.load(npz)
        tau = z["tau"].astype(np.int32)
        fl = z["sign_flips"].astype(np.int32)
        u = z["u_T"].astype(np.float32)
        m = z["m_T"].astype(np.float32)
        v = z["v_T"].astype(np.float32)
        act = z["active_steps"].astype(np.int32)
        T = int(d["steps"])
        hit = tau > 0
        surv = ~hit
        vhat = v / (1.0 - 0.999 ** T)
        ratio_T = np.abs(m) / (np.sqrt(vhat) + 1e-8)
        r = dict(sur=sur, lr=lr, eps=eps, seed=seed, T=T,
                 sat=d["sat_final"], hit=float(hit.mean()),
                 tau_med=float(np.median(tau[hit])) if hit.any() else np.nan,
                 over_med=float(np.median(np.abs(u[hit]) - eps)) if hit.any() else np.nan,
                 u_surv_med=float(np.median(np.abs(u[surv]))) if surv.any() else np.nan,
                 ratio_surv_med=float(np.median(ratio_T[surv])) if surv.any() else np.nan,
                 ratio_surv_q10=float(np.percentile(ratio_T[surv], 10)) if surv.any() else np.nan,
                 ratio_surv_q90=float(np.percentile(ratio_T[surv], 90)) if surv.any() else np.nan,
                 flip_hit_perstep=float(np.median(fl[hit] / np.maximum(act[hit], 1))) if hit.any() else np.nan,
                 flip_surv_perstep=float(np.median(fl[surv]) / T) if surv.any() else np.nan,
                 fl_surv_med=float(np.median(fl[surv])) if surv.any() else np.nan,
                 surv_frac=float(surv.mean()))
        d_ = d
        sp = d_.get("survivor", {}).get("snap_abs_u_quantiles", [])
        r["snap"] = {int(s["t"]): s.get("p50") for s in sp}
        adj = d_.get("survivor", {}).get("adjacent_snap", [])
        r["adj"] = {int(x["t1"]): (x.get("median_abs_du"), x.get("outward_frac")) for x in adj}
        r["sat_path"] = d_["sat_by_step"]
        r["act_ratio"] = d_["active_ratio_median_by_step"]
        rows.append(r)

    surs = sorted({r["sur"] for r in rows})
    lrs = sorted({r["lr"] for r in rows})
    epss = sorted({r["eps"] for r in rows})

    def agg(field, keyf=lambda r: (r["sur"], r["lr"], r["eps"])):
        g = defaultdict(list)
        for r in rows:
            g[keyf(r)].append(r[field])
        return g

    # ---------------- Q2: ratio_T & step decay ----------------------------
    P("## Q2  Adam step scale\n")
    P("### ratio_T = |m_T|/sqrt(vhat_T) among survivors (per cell: 3-seed mean)\n")
    P("| surrogate | lr | " + " | ".join(f"eps={e:g}" for e in epss) + " |")
    P("|---|---|" + "---|" * len(epss))
    g = agg("ratio_surv_med")
    for s in surs:
        for lr in lrs:
            cells = []
            for e in epss:
                v = stats(g.get((s, lr, e), []))
                cells.append("–" if v is None else f"{v['mean']:.3f}±{v['sd']:.3f}")
            P(f"| {s} | {lr:g} | " + " | ".join(cells) + " |")
    P("")
    allr = [r["ratio_surv_med"] for r in rows if np.isfinite(r["ratio_surv_med"])]
    st = stats(allr)
    P(f"pooled over 108 cells: median-of-medians mean {st['mean']:.3f} sd {st['sd']:.3f} "
      f"range [{st['min']:.3f}, {st['max']:.3f}]")
    g1 = defaultdict(list)
    for r in rows:
        g1[r["lr"]].append(r["ratio_surv_med"])
    for lr in lrs:
        v = stats(g1[lr]); P(f"- lr={lr:g}: {v['mean']:.3f} ± {v['sd']:.3f} (n={v['n']})")
    P("")
    # active ratio path (median over active coords) averaged over cells
    P("### active-ratio path (median over active coords, mean over cells) — step decay\n")
    P("| step | " + " | ".join(f"lr={lr:g}" for lr in lrs) + " |")
    P("|---|" + "---|" * len(lrs))
    for step in (1, 5, 10, 20, 40, 60, 100, 150, 200):
        cells = []
        for lr in lrs:
            vals = [r["act_ratio"][step - 1] for r in rows if r["lr"] == lr and
                    len(r["act_ratio"]) >= step and r["act_ratio"][step - 1] is not None]
            cells.append("–" if not vals else f"{np.nanmean(vals):.3f}")
        P(f"| {step} | " + " | ".join(cells) + " |")
    P("")

    # ---------------- Q3: flip rates --------------------------------------
    P("## Q3  sign flips per active step\n")
    P("| surrogate | lr | eps | hit: flips/(tau-1) | survivor: flips/T |")
    P("|---|---|---|---|---|")
    for s in surs:
        for lr in lrs:
            for e in epss:
                hh = [r["flip_hit_perstep"] for r in rows if (r["sur"], r["lr"], r["eps"]) == (s, lr, e)]
                hs = [r["flip_surv_perstep"] for r in rows if (r["sur"], r["lr"], r["eps"]) == (s, lr, e)]
                vh = stats(hh); vs = stats(hs)
                P(f"| {s} | {lr:g} | {e:g} | "
                  f"{'–' if vh is None else f'{vh['mean']:.2f}±{vh['sd']:.2f}'} | "
                  f"{'–' if vs is None else f'{vs['mean']:.2f}±{vs['sd']:.2f}'} |")
    P("")
    for lr in lrs:
        hh = [r["flip_hit_perstep"] for r in rows if r["lr"] == lr]
        hs = [r["flip_surv_perstep"] for r in rows if r["lr"] == lr]
        P(f"- lr={lr:g}: hit flips/active step {np.nanmean(hh):.3f} (sd {np.nanstd(hh):.3f}); "
          f"survivor flips/step {np.nanmean(hs):.3f} (sd {np.nanstd(hs):.3f})")
    P("")

    # ---------------- Q1: displacement ------------------------------------
    P("## Q1  displacement / saturation path\n")
    P("### sat_final, hit frac, tau_med, overshoot, survivor |u_T| (per cell: 3-seed mean±sd)\n")
    P("| surrogate | lr | eps | sat | hit | tau_med | overshoot | surv |u_T| med | sat(100) | sat(200)-sat(100) |")
    P("|---|---|---|---|---|---|---|---|---|---|")

    def sat_at(r, t):
        sp = r.get("sat_path") or []
        return sp[t - 1] if len(sp) >= t else np.nan

    for s in surs:
        for lr in lrs:
            for e in epss:
                sub = [r for r in rows if (r["sur"], r["lr"], r["eps"]) == (s, lr, e)]
                f = lambda k: stats([r[k] for r in sub])
                sat = f("sat"); hitv = f("hit"); tau = f("tau_med"); ov = f("over_med")
                us = f("u_surv_med")
                s100 = stats([sat_at(r, 100) for r in sub])
                g100 = stats([sat_at(r, 200) - sat_at(r, 100) for r in sub])
                P(f"| {s} | {lr:g} | {e:g} | {sat['mean']:.3f}±{sat['sd']:.3f} | {hitv['mean']:.2f} | "
                  f"{tau['mean']:.0f} | {ov['mean']:.3f} | {us['mean']:.3f} | {s100['mean']:.3f} | "
                  f"{g100['mean']:+.3f} |")
    P("")
    P("### growth from T=100 to T=200: distribution over 108 cells\n")
    gs = []
    for r in rows:
        v = sat_at(r, 200) - sat_at(r, 100)
        if np.isfinite(v):
            gs.append(v)
    gs = np.array(gs)
    P(f"- sat(200)-sat(100): mean {gs.mean():+.4f}, median {np.median(gs):+.4f}, "
      f"q10 {np.percentile(gs,10):+.4f}, q90 {np.percentile(gs,90):+.4f}; "
      f"fraction cells still growing (>+0.01): {(gs>0.01).mean():.2f}; cells >+0.05: {(gs>0.05).mean():.2f}")
    P("")
    # snapshot motion of survivors (convnext-level)
    P("### survivor motion between snapshots (all cells with snapshots)\n")
    for key in ("median_abs_du", "outward_frac"):
        byt = defaultdict(list)
        for r in rows:
            for t1, (du, out) in r["adj"].items():
                v = du if key == "median_abs_du" else out
                if v is not None:
                    byt[t1].append(v)
        P(f"- {key}: " + "; ".join(f"t={t}: {np.mean(v):.4f}" for t, v in sorted(byt.items())))
    P("")
    P("### survivor |u| median at snapshots (mean over cells)\n")
    byt = defaultdict(list)
    for r in rows:
        for t, v in r["snap"].items():
            if v is not None:
                byt[t].append(v)
    P("; ".join(f"t={t}: {np.mean(v):.4f}" for t, v in sorted(byt.items())))
    P("")

    # ---------------- write -----------------------------------------------
    txt = "\n".join(lines) + "\n"
    if a.md:
        open(a.md, "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
