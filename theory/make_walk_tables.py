#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_walk_tables.py -- generate Appendix F numbers/table from the shipped JSONs.

Outputs (relative to the icml2027 paper dir):
  tables/walk_numbers.tex        \newcommand macros for every number quoted in App. F
  tables/walk_crossbudget.tex    the 4x3 cross-budget table (replaces the inline tabular)

Inputs (sibling result dirs of icml2027/):
  results_walk2, results_tsweep, results_tsc_tsweep, results_cross_budget,
  results_screen50, results_ste, results_unclamped,
  results_fewshot_sota + results_surr6 (archived T=200 sat for the screen)

Run:  python theory/make_walk_tables.py            (from the artifact root)
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../meta_uap
_d = os.path.join(ROOT, "icml2027", "tables")
if not os.path.isdir(_d) and os.path.isdir(os.path.join(ROOT, "paper", "tables")):
    _d = os.path.join(ROOT, "paper", "tables")
OUT = os.environ.get("WALK_OUT", _d)


def r2(x, nd=3):
    return round(float(x), nd)


def f3(x):
    return f"{x:.3f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- walk2
def walk2_stats():
    js = sorted(f for f in glob.glob(os.path.join(ROOT, "results_walk2", "walk2_*.json"))
                if "derived" not in os.path.basename(f))
    cells = {}
    for f in js:
        d = json.load(open(f))
        cells[(d["surrogate"], round(d["lr"], 3), round(d["eps"], 3), d["seed"])] = d
    growth_cell = defaultdict(list)
    snap50, snap200 = [], []
    ratios, survU, outward, overshoot = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    act = defaultdict(lambda: defaultdict(list))
    tau_med_05_01 = []
    tau_cell = defaultdict(list)
    for (s, lr, eps, sd), d in cells.items():
        sp = d["sat_by_step"]
        growth_cell[(s, lr, eps)].append(sp[-1] - sp[99])
        # sat_below json paths
        sv = d["survivor"]
        ratios[lr].append(sv["ratio_T_quantiles"]["p50"])
        survU[lr].append(sv["u_T_abs_quantiles"]["p50"])
        for adj in sv["adjacent_snap"]:
            if adj["t1"] == 40 and adj["median_abs_du"] is not None:
                snap50.append(adj["median_abs_du"])
            if adj["t1"] == 200 and adj["median_abs_du"] is not None:
                snap200.append(adj["median_abs_du"])
            if adj["outward_frac"] is not None:
                outward[adj["t1"]].append(adj["outward_frac"])
        overshoot[lr].append(d["hit"]["overshoot_quantiles"]["p50"])
        ar = d["active_ratio_median_by_step"]
        act[lr][20].append(ar[19]); act[lr][200].append(ar[-1])
        if abs(lr - 0.05) < 1e-9 and abs(eps - 0.1) < 1e-9:
            tau_cell[s].append(d["hit"]["tau_quantiles"]["p50"])

    gm = sorted(float(np.median(v)) for v in growth_cell.values())
    n_rise = sum(1 for v in growth_cell.values() if float(np.mean(v)) > 0.01)

    # flips: from npz when the 965 MB arrays are present, else from the compact
    # walk2_derived.json computed by make_walk2_derived.py (same numbers).
    fl_hit = defaultdict(list); fl_surv = defaultdict(list)
    npzs = glob.glob(os.path.join(ROOT, "results_walk2", "walk2_*.npz"))
    if npzs:
        for f in npzs:
            z = np.load(f)
            tau = z["tau"].astype(np.int32); fl = z["sign_flips"].astype(np.int32)
            act_steps = z["active_steps"].astype(np.int32)
            base = os.path.basename(f)[:-4].split("_")
            lr = round(float(base[-3][2:]), 3)
            hit = tau > 0; surv = ~hit
            if hit.any():
                fl_hit[lr].append(float(np.median(fl[hit] / np.maximum(act_steps[hit], 1))))
            if surv.any():
                fl_surv[lr].append(float(np.median(fl[surv])) / 200.0)
    else:
        dvp = os.path.join(ROOT, "results_walk2", "walk2_derived.json")
        for stem, r in json.load(open(dvp)).items():
            lr = round(float(stem.split("_")[-3][2:]), 3)
            if r["flip_hit_perstep"] is not None:
                fl_hit[lr].append(r["flip_hit_perstep"])
            if r["flip_surv_perstep"] is not None:
                fl_surv[lr].append(r["flip_surv_perstep"])

    out = {
        "growth_med": gm[len(gm) // 2] if len(gm) % 2 else 0.5 * (gm[len(gm)//2 - 1] + gm[len(gm)//2]),
        "n_rise": n_rise, "n_cells": len(growth_cell),
        "snap50": float(np.mean(snap50)), "snap200": float(np.mean(snap200)),
        "ratio_mean": float(np.mean(ratios[0.01] + ratios[0.05])),
        "ratio_sd": float(np.std(ratios[0.01] + ratios[0.05], ddof=1)),
        "ratio_lo": float(np.min(ratios[0.01] + ratios[0.05])),
        "ratio_hi": float(np.max(ratios[0.01] + ratios[0.05])),
        "act_01_20": float(np.mean(act[0.01][20])), "act_05_20": float(np.mean(act[0.05][20])),
        "act_01_200": float(np.mean(act[0.01][200])), "act_05_200": float(np.mean(act[0.05][200])),
        "flip_hit_01": float(np.mean(fl_hit[0.01])), "flip_hit_01_sd": float(np.std(fl_hit[0.01], ddof=1)),
        "flip_hit_05": float(np.mean(fl_hit[0.05])), "flip_hit_05_sd": float(np.std(fl_hit[0.05], ddof=1)),
        "flip_surv_01": float(np.mean(fl_surv[0.01])), "flip_surv_01_sd": float(np.std(fl_surv[0.01], ddof=1)),
        "flip_surv_05": float(np.mean(fl_surv[0.05])), "flip_surv_05_sd": float(np.std(fl_surv[0.05], ddof=1)),
        "survU_lo": float(np.min(survU[0.01] + survU[0.05])), "survU_hi": float(np.max(survU[0.01] + survU[0.05])),
        "out_lo": float(min(np.mean(v) for v in outward.values())),
        "out_hi": float(max(np.mean(v) for v in outward.values())),
        "ov_01": float(np.median(overshoot[0.01])), "ov_05": float(np.median(overshoot[0.05])),
        "ov_01_lo": float(np.min(overshoot[0.01])), "ov_01_hi": float(np.max(overshoot[0.01])),
        "ov_05_lo": float(np.min(overshoot[0.05])), "ov_05_hi": float(np.max(overshoot[0.05])),
        "tau_t05_e01_lo": float(np.min([np.mean(v) for v in tau_cell.values()])),
        "tau_t05_e01_hi": float(np.max([np.mean(v) for v in tau_cell.values()])),
        "dead_max": float(max(d["dead"]["frac"] for d in cells.values())),
    }
    return out, cells


# --------------------------------------------------------------------------- tsweep
def tsweep_stats():
    def load(dirname, arm, pat):
        rows = defaultdict(list)
        import re
        for f in glob.glob(os.path.join(ROOT, dirname, "*.json")):
            d = json.load(open(f)); sur = d["surrogate"]; sd = d["seed"]
            m = re.search(pat, os.path.basename(f))
            if not m or arm not in d["methods"]:
                continue
            T = int(m.group(1))
            for eps, b in d["methods"][arm].items():
                tg = [t for t in b if t != sur]
                rows[(sur, T, round(float(eps), 2))].append(
                    (b[sur]["sat_frac"], 100.0 * float(np.mean([b[t]["fr_all"] for t in tg]))))
        return rows

    d = load("results_tsweep", "direct", r"tsweep(\d+)_")
    w = load("results_tsweep", "reuse_lws", r"tsweep(\d+)_")
    tsc = defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "results_tsc_tsweep", "*.json")):
        dd = json.load(open(f)); sur = dd["surrogate"]; sd = dd["seed"]
        import re
        m = re.search(r"tsc(\d+)_", os.path.basename(f)); T = int(m.group(1))
        for eps, b in dd["methods"]["tsc"].items():
            tg = [t for t in b if t != sur]
            tsc[(sur, T, round(float(eps), 2))].append(
                (b[sur]["sat_frac"], 100.0 * float(np.mean([b[t]["fr_all"] for t in tg]))))

    def mean(rows, k, i):
        v = rows.get(k, [])
        return float(np.mean([x[i] for x in v])) if v else float("nan")

    # counts: sat_pb up, deficit down, dFR down from T=200 -> T=800 (per surrogate x eps)
    pairs = [(s, e) for s in ("resnet50", "convnext_tiny") for e in (0.1, 0.2, 0.3)]
    up = down = dfr_down = 0
    for s, e in pairs:
        a = mean(d, (s, 200, e), 0); b = mean(d, (s, 800, e), 0)
        up += b > a
        dw = mean(w, (s, 200, e), 0) - a; dw8 = mean(w, (s, 800, e), 0) - b
        down += dw8 < dw
        f0 = mean(w, (s, 200, e), 1) - mean(d, (s, 200, e), 1)
        f8 = mean(w, (s, 800, e), 1) - mean(d, (s, 800, e), 1)
        # signed criterion: the gap (scale-up minus per-budget) shrinks
        dfr_down += f8 < f0
    out = {"up": up, "down": down, "dfr_down": dfr_down, "n": len(pairs)}
    # specific cells
    out["res_e2_sat"] = [mean(d, ("resnet50", T, 0.2), 0) for T in (200, 400, 800)]
    out["res_e2_dfr"] = [mean(w, ("resnet50", T, 0.2), 1) - mean(d, ("resnet50", T, 0.2), 1)
                         for T in (200, 400, 800)]
    out["res_e3_dfr"] = [mean(w, ("resnet50", T, 0.3), 1) - mean(d, ("resnet50", T, 0.3), 1)
                         for T in (200, 400, 800)]
    out["conv_e3_dfr"] = [mean(w, ("convnext_tiny", T, 0.3), 1) - mean(d, ("convnext_tiny", T, 0.3), 1)
                          for T in (200, 400, 800)]
    out["conv_e1_dfr"] = [mean(w, ("convnext_tiny", T, 0.1), 1) - mean(d, ("convnext_tiny", T, 0.1), 1)
                          for T in (200, 400, 800)]
    out["res_e2_def"] = [mean(w, ("resnet50", T, 0.2), 0) - mean(d, ("resnet50", T, 0.2), 0)
                         for T in (200, 400, 800)]
    out["res_e3_def"] = [mean(w, ("resnet50", T, 0.3), 0) - mean(d, ("resnet50", T, 0.3), 0)
                         for T in (200, 400, 800)]
    # tsc
    def tm(rows, k, i):
        v = rows.get(k, [])
        return float(np.mean([x[i] for x in v])) if v else float("nan")
    out["tsc_conv_e3_sat"] = [tm(tsc, ("convnext_tiny", T, 0.3), 0) for T in (200, 800)]
    out["tsc_res_e3_sat"] = [tm(tsc, ("resnet50", T, 0.3), 0) for T in (200, 800)]
    out["tsc_e2_sat_delta"] = [tm(tsc, ("resnet50", T, 0.2), 0) - tm(tsc, ("resnet50", 200, 0.2), 0)
                               for T in (800,)]
    out["tsc_e2_sat_delta_conv"] = [tm(tsc, ("convnext_tiny", 800, 0.2), 0) - tm(tsc, ("convnext_tiny", 200, 0.2), 0)]
    out["tsc_res_e2_fr"] = [tm(tsc, ("resnet50", T, 0.2), 1) for T in (200, 800)]
    out["tsc_conv_e2_fr"] = [tm(tsc, ("convnext_tiny", T, 0.2), 1) for T in (200, 800)]
    out["tsc_max_dfr"] = max(abs(tm(tsc, (s, 800, e), 1) - tm(tsc, (s, 200, e), 1))
                             for s in ("resnet50", "convnext_tiny") for e in (0.1, 0.2, 0.3))
    out["dir_e2_dfr"] = mean(d, ("resnet50", 800, 0.2), 1) - mean(d, ("resnet50", 200, 0.2), 1)
    out["dir_e3_dfr"] = mean(d, ("resnet50", 800, 0.3), 1) - mean(d, ("resnet50", 200, 0.3), 1)
    return out, tsc


# --------------------------------------------------------------------------- cross budget
def cross_stats():
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "results_cross_budget", "*.json")))]
    bb = defaultdict(list)
    for r in recs:
        for k, v in r["bb"].items():
            bb[(r["surrogate"], k)].append(100 * v)
    as_ = [0.05, 0.1, 0.2, 0.3]; bs = [0.1, 0.2, 0.3]
    table = {}
    for s in ("resnet50", "convnext_tiny"):
        for a in as_:
            vals = [float(np.mean(bb[(s, f"{a:g}->{b:g}")])) for b in bs]
            table[(s, a)] = vals
    # sanity: a=.05 vs archived reuse_lws
    arch = defaultdict(list)
    for dn in ("results_fewshot_sota", "results_surr6"):
        for f in glob.glob(os.path.join(ROOT, dn, "*.json")):
            d = json.load(open(f)); sur = d["surrogate"]
            if sur not in ("resnet50", "convnext_tiny"):
                continue
            m = d.get("methods", {}).get("reuse_lws")
            if not m:
                continue
            for eps, b in m.items():
                tg = [t for t in b if t != sur]
                arch[(sur, round(float(eps), 2))].append(100.0 * float(np.mean([b[t]["fr_all"] for t in tg])))
    diffs = []
    for s in ("resnet50", "convnext_tiny"):
        for b in bs:
            diffs.append(abs(table[(s, 0.05)][bs.index(b)] - float(np.mean(arch[(s, b)]))))
    return table, float(max(diffs))


# --------------------------------------------------------------------------- screen50
def screen_stats():
    short = defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "results_screen50", "*.json")):
        d = json.load(open(f)); sur = d["surrogate"]
        for m, em in d.get("methods", {}).items():
            for eps, b in em.items():
                if sur in b:
                    short[(m, sur, round(float(eps), 2))].append(b[sur]["sat_frac"])
    arch = defaultdict(list)
    for dn in ("results_fewshot_sota", "results_surr6"):
        for f in glob.glob(os.path.join(ROOT, dn, "*.json")):
            d = json.load(open(f)); sur = d["surrogate"]
            for m, em in d.get("methods", {}).items():
                for eps, b in em.items():
                    if sur in b:
                        arch[(m, sur, round(float(eps), 2))].append(b[sur]["sat_frac"])
    rows = []
    for k in sorted(short):
        if k in arch:
            rows.append((k[0], k[1], k[2], float(np.mean(short[k])), float(np.mean(arch[k]))))
    a = np.array([r[3] for r in rows]); b = np.array([r[4] for r in rows])

    def rank(x):
        o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float); return r

    rho = float(np.corrcoef(rank(a), rank(b))[0, 1])
    A = np.c_[a, np.ones_like(a)]
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    mae = float(np.abs(A @ coef - b).mean())
    per = {}
    for m in sorted(set(r[0] for r in rows)):
        rr = [r for r in rows if r[0] == m]
        x = np.array([t[3] for t in rr]); y = np.array([t[4] for t in rr])
        per[m] = float(np.corrcoef(rank(x), rank(y))[0, 1])
    return dict(rho=rho, slope=float(coef[0]), intercept=float(coef[1]), mae=mae,
                n=len(rows), per=per)


# --------------------------------------------------------------------------- ste / path dependence
def ste_stats():
    ste = {}
    for f in glob.glob(os.path.join(ROOT, "results_ste", "ste_*.json")):
        d = json.load(open(f))
        ste[(d["surrogate"], round(float(d["theta"]), 2), d["mode"])] = \
            ste.get((d["surrogate"], round(float(d["theta"]), 2), d["mode"]), {})
        ste[(d["surrogate"], round(float(d["theta"]), 2), d["mode"])][d["seed"]] = d
    unc = {}
    for f in glob.glob(os.path.join(ROOT, "results_unclamped", "unclamped_*.json")):
        d = json.load(open(f))
        unc[(d["surrogate"], round(float(d["lr"]), 2), d["seed"])] = d
    # vgg theta .1: clamp sat = Pmax(clamp); ste Pmax; free Pmax
    def avg_pmax(sur, th, mode):
        vals = [v["P_max_gt_theta"] for v in ste[(sur, th, mode)].values()]
        return float(np.mean(vals)) if vals else float("nan")

    v_10_cl = avg_pmax("vgg16_bn", 0.1, "clamp")
    v_10_st = avg_pmax("vgg16_bn", 0.1, "ste")
    v_10_fr = float(np.mean([d["P_max_gt"]["0.1"] for k, d in unc.items()
                             if k[0] == "vgg16_bn" and k[1] == 0.01]))
    t_10_cl = avg_pmax("vit_b_16", 0.1, "clamp")
    t_10_st = avg_pmax("vit_b_16", 0.1, "ste")
    t_10_fr = float(np.mean([d["P_max_gt"]["0.1"] for k, d in unc.items()
                             if k[0] == "vit_b_16" and k[1] == 0.01]))
    # capped probe (trained at eps=.3, clamped) read of sat(.1): P(max>.1) - sat(.1)
    cap = {}
    for f in glob.glob(os.path.join(ROOT, "results_unclamped_cap", "unclamped_*.json")):
        d = json.load(open(f))
        cap.setdefault(d["surrogate"], []).append(d["P_max_gt"]["0.1"])
    return dict(v_cl=v_10_cl, v_st=v_10_st, v_fr=v_10_fr, t_cl=t_10_cl, t_st=t_10_st, t_fr=t_10_fr,
                cap_vgg=float(np.mean(cap.get("vgg16_bn", [float("nan")]))),
                cap_vit=float(np.mean(cap.get("vit_b_16", [float("nan")]))))


def walk2_path_dependence(cells):
    """P(max_t |u_t|>theta) from the *eps-run* snapshots vs sat(theta) (theta-run)."""
    import os
    data = defaultdict(dict)
    npzs = glob.glob(os.path.join(ROOT, "results_walk2", "walk2_*.npz"))
    if npzs:
        for f in npzs:
            b = os.path.basename(f)[:-4].split("_")
            seed = int(b[-1][4:]); eps = float(b[-2][3:]); lr = float(b[-3][2:]); sur = "_".join(b[1:-3])
            z = np.load(f)
            mx = np.abs(z["u_snap"].astype(np.float32)).max(axis=0)
            data[(sur, lr, seed)][eps] = (float((np.abs(z["u_T"]).astype(np.float32) >= eps - 1e-4).mean()), mx)
        out05 = []
        for (sur, lr, sd), dd in data.items():
            if abs(lr - 0.05) > 1e-9 or 0.1 not in dd or 0.2 not in dd or 0.3 not in dd:
                continue
            for e_run in (0.2, 0.3):
                for th in (0.1, 0.2):
                    if th >= e_run:
                        continue
                    out05.append(float((dd[e_run][1] > th).mean()) - dd[th][0])
        return float(np.max(np.abs(out05))) if out05 else float("nan")
    # fallback: compact derived json (per-cell scalar fractions, same quantity)
    dv = json.load(open(os.path.join(ROOT, "results_walk2", "walk2_derived.json")))
    for stem, r in dv.items():
        b = stem.split("_")
        seed = int(b[-1][4:]); eps = float(b[-2][3:]); lr = float(b[-3][2:]); sur = "_".join(b[1:-3])
        data[(sur, lr, seed)][eps] = (r["sat_eps"],
                                      {"0.1": r["pmax_gt_0p1"], "0.2": r["pmax_gt_0p2"]})
    out05 = []
    for (sur, lr, sd), dd in data.items():
        if abs(lr - 0.05) > 1e-9 or 0.1 not in dd or 0.2 not in dd or 0.3 not in dd:
            continue
        for e_run in (0.2, 0.3):
            for th in (0.1, 0.2):
                if th >= e_run:
                    continue
                out05.append(dd[e_run][1][f"{th:.1f}"] - dd[th][0])
    return float(np.max(np.abs(out05))) if out05 else float("nan")


def main():
    w2, cells = walk2_stats()
    ts, tsc_rows = tsweep_stats()
    cross_table, cross_sanity = cross_stats()
    scr = screen_stats()
    ste = ste_stats()
    path05 = walk2_path_dependence(cells)

    M = {}
    # walk2 block
    M["WsatGrowthMed"] = f"{w2['growth_med']:.3f}"
    M["WnRise"] = str(w2["n_rise"]); M["WnCells"] = str(w2["n_cells"])
    M["WsnapA"] = f"{w2['snap50']:.3f}"; M["WsnapB"] = f"{w2['snap200']:.3f}"
    M["WratioMed"] = f"{w2['ratio_mean']:.3f}"; M["WratioSd"] = f"{w2['ratio_sd']:.3f}"
    M["WratioLo"] = f"{w2['ratio_lo']:.3f}"; M["WratioHi"] = f"{w2['ratio_hi']:.3f}"
    M["WactTwentyA"] = f"{w2['act_01_20']:.2f}"; M["WactTwentyB"] = f"{w2['act_05_20']:.2f}"
    M["WactEndA"] = f"{w2['act_01_200']:.2f}"; M["WactEndB"] = f"{w2['act_05_200']:.2f}"
    for k, nm in (("flip_hit_01", "WFlipHitLo"), ("flip_hit_01_sd", "WFlipHitLoSd"),
                  ("flip_hit_05", "WFlipHitHi"), ("flip_hit_05_sd", "WFlipHitHiSd"),
                  ("flip_surv_01", "WFlipSurvLo"), ("flip_surv_01_sd", "WFlipSurvLoSd"),
                  ("flip_surv_05", "WFlipSurvHi"), ("flip_surv_05_sd", "WFlipSurvHiSd")):
        M[nm] = f"{w2[k]:.3f}"
    M["WsurvULo"] = f"{w2['survU_lo']:.2f}"; M["WsurvUHi"] = f"{w2['survU_hi']:.2f}"
    M["WoutLo"] = f"{w2['out_lo']:.2f}"; M["WoutHi"] = f"{w2['out_hi']:.2f}"
    M["WovLo"] = f"{w2['ov_01_lo']:.2f}"; M["WovHi"] = f"{w2['ov_01_hi']:.2f}"
    M["WovLoHi"] = f"{w2['ov_05_lo']:.2f}"; M["WovHiHi"] = f"{w2['ov_05_hi']:.2f}"
    M["WtauA"] = str(int(round(w2["tau_t05_e01_lo"]))); M["WtauB"] = str(int(round(w2["tau_t05_e01_hi"])))
    # tsweep block
    M["WtsUp"] = str(ts["up"]); M["WtsDown"] = str(ts["down"]); M["WtsDfrDown"] = str(ts["dfr_down"])
    M["WtsN"] = str(ts["n"])
    for i, v in zip(("A", "B", "C"), ts["res_e2_sat"]):
        M["WtsSat" + i] = f"{v:.3f}"
    for i, v in zip(("A", "B", "C"), ts["res_e2_dfr"]):
        M["WtsResEtwoDfr" + i] = f"{v:.1f}"
    for i, v in zip(("A", "B", "C"), ts["res_e3_dfr"]):
        M["WtsResEthreeDfr" + i] = f"{v:.1f}"
    for i, v in zip(("A", "B", "C"), ts["conv_e3_dfr"]):
        M["WtsConvEthreeDfr" + i] = f"{v:.1f}"
    for i, v in zip(("A", "B", "C"), ts["conv_e1_dfr"]):
        M["WtsConvEoneDfr" + i] = f"{v:.1f}"
    for i, v in zip(("A", "B", "C"), ts["res_e2_def"]):
        M["WtsResEtwoDef" + i] = f"{v:.2f}"
    for i, v in zip(("A", "B", "C"), ts["res_e3_def"]):
        M["WtsResEthreeDef" + i] = f"{v:.2f}"
    # tsc
    M["WtscConvSatA"] = f"{ts['tsc_conv_e3_sat'][0]:.3f}"
    M["WtscConvSatB"] = f"{ts['tsc_conv_e3_sat'][1]:.3f}"
    M["WtscResSatA"] = f"{ts['tsc_res_e3_sat'][0]:.3f}"
    M["WtscResSatB"] = f"{ts['tsc_res_e3_sat'][1]:.3f}"
    M["WtscEtwoDeltaA"] = f"{ts['tsc_e2_sat_delta'][0]:.2f}"
    M["WtscEtwoDeltaB"] = f"{ts['tsc_e2_sat_delta_conv'][0]:.2f}"
    M["WtscResEtwoFrA"] = f"{ts['tsc_res_e2_fr'][0]:.1f}"
    M["WtscResEtwoFrB"] = f"{ts['tsc_res_e2_fr'][1]:.1f}"
    M["WtscConvEtwoFrA"] = f"{ts['tsc_conv_e2_fr'][0]:.1f}"
    M["WtscConvEtwoFrB"] = f"{ts['tsc_conv_e2_fr'][1]:.1f}"
    M["WtscMaxDfr"] = f"{ts['tsc_max_dfr']:.0f}"
    M["WdirEtwoDfr"] = f"{ts['dir_e2_dfr']:.1f}"
    M["WdirEthreeDfr"] = f"{ts['dir_e3_dfr']:.1f}"
    # cross budget
    M["WcrossSanity"] = f"{cross_sanity:.1f}"
    M["WcbConvGain"] = f"{np.mean(cross_table[('convnext_tiny', 0.1)]) - np.mean(cross_table[('convnext_tiny', 0.05)]):.1f}"
    words = ["", "One", "Two", "Three", "Four"]
    for label, sname in (("Res", "resnet50"), ("Conv", "convnext_tiny")):
        for i, a in enumerate((0.05, 0.1, 0.2, 0.3)):
            vals = cross_table[(sname, a)]
            M[f"Wcb{label}Min{words[i+1]}"] = f"{min(vals):.1f}"
            M[f"Wcb{label}Mean{words[i+1]}"] = f"{np.mean(vals):.1f}"
    # screen
    M["WscrRho"] = f"{scr['rho']:.3f}"
    M["WscrCell"] = str(scr["n"])
    M["WscrDirect"] = f"{scr['per'].get('direct', float('nan')):.2f}"
    M["WscrTsc"] = f"{scr['per'].get('tsc', float('nan')):.2f}"
    M["WscrFfa"] = f"{scr['per'].get('ffa', float('nan')):.2f}"
    M["WscrSlope"] = f"{scr['slope']:.3f}"
    M["WscrInt"] = f"{scr['intercept']:.3f}"
    M["WscrMae"] = f"{scr['mae']:.3f}"
    # path dependence
    M["WvggPath"] = f"{ste['cap_vgg'] - ste['v_cl']:.2f}"
    M["WvitPath"] = f"{ste['cap_vit'] - ste['t_cl']:.2f}"
    M["WsteFrac"] = f"{(ste['v_st'] - ste['v_cl']) / max(ste['v_fr'] - ste['v_cl'], 1e-9):.2f}"
    M["WpathMax"] = f"{path05:.2f}"

    # ---- write macro file ----
    lines = ["% AUTO-GENERATED by theory/make_walk_tables.py -- DO NOT EDIT BY HAND",
             "% numbers quoted in Appendix F (app:walk)"]
    for k in sorted(M):
        lines.append("\\newcommand{\\%s}{%s}" % (k, M[k]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "walk_numbers.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---- write cross-budget table ----
    def row(s, a, idx):
        v = cross_table[(s, a)]
        return (f"${a:.2f}$ & " + " & ".join(f"{x:.1f}" for x in v) +
                f" & {min(v):.1f} / {np.mean(v):.1f} \\\\")

    T = [r"\begin{tabular}{lcccc}", r"\toprule",
         r" & \multicolumn{3}{c}{deploy $b$} & \\",
         r"\cmidrule(lr){2-4}",
         r"train $a$ & $0.1$ & $0.2$ & $0.3$ & $\min_b$ / $\mathrm{mean}_b$ \\",
         r"\midrule", r"\multicolumn{5}{l}{\emph{ResNet-50}} \\"]
    for a in (0.05, 0.1, 0.2, 0.3):
        T.append(row("resnet50", a, 0))
    T += [r"\midrule", r"\multicolumn{5}{l}{\emph{ConvNeXt-T}} \\"]
    for a in (0.05, 0.1, 0.2, 0.3):
        T.append(row("convnext_tiny", a, 0))
    T += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "walk_crossbudget.tex"), "w", encoding="utf-8") as fh:
        fh.write("% AUTO-GENERATED by theory/make_walk_tables.py -- DO NOT EDIT BY HAND\n")
        fh.write("\n".join(T) + "\n")

    print("wrote tables/walk_numbers.tex (%d macros) and tables/walk_crossbudget.tex" % len(M))
    for k in sorted(M):
        print(f"  {k:22s} {M[k]}")


if __name__ == "__main__":
    main()
