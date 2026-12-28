#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_tsweep.py — read results_tsweep/*.json and test the finite-horizon
prediction for the per-budget arm:

    train the per-budget arm longer (--steps T = 200 -> 400 -> 800),
    keep the scale-up arm at eps_w=0.05 trained for the same T,
    then predict:   sat_pb(T) ↑,  deficit(T)=sat_w−sat_pb ↓,  Δ_FR(T) ↓.

Files read:  $OUT/results_fewshot_sota_imagenet_tsweep{T}_{S}_seed{seed}.json
             produced by theory/slurm_tsweep.sh (run_fewshot_sota.py with
             --scaleup_opt lws --per_eps_only direct --skip_ceiling).
JSON shape:  methods[method][str(eps)][target] = {fr_all, asr_correct, sat_frac}
             sat_frac is a property of the UAP tensor (same for every target).

Definitions (mirror make_tables.py::t9_diagonal and analyze_fewshot_sota.py):
  sat_pb   = sat_frac of  methods["direct"]   at eps   (per-budget retrain)
  sat_w    = sat_frac of  methods["reuse_lws"] at eps  (scale-up from eps_w=.05;
             mathematically constant in eps, we check that)
  deficit  = sat_w − sat_pb                          (paired within a seed)
  FR(m)    = 100 * mean_{t != surrogate} fr_all     (black-box mean, pp)
  Δ_FR     = FR(reuse_lws) − FR(direct)              (pp, paired within a seed)
  seed sd  = std(ddof=1) over the 3 seeds (0 when n=1)

Usage:
  python theory/analyze_tsweep.py                 # auto-detect results_tsweep
  python theory/analyze_tsweep.py --dir results_tsweep --extra-dir /path/T200_ctrl
  python theory/analyze_tsweep.py --dir ... --out-md theory/TSWEEP_REPORT.md
No GPU / torch needed — json + numpy only.  Works with any subset of T values
(with one T it prints the table and says "need >=2 T for the trend test").
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

EPS_DEFAULT = (0.1, 0.2, 0.3)
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# JSON helpers (same conventions as analyze_fewshot_sota / make_tables)
# ---------------------------------------------------------------------------
def find_eps_key(block, eps):
    for k in block:
        try:
            if abs(float(k) - eps) < 1e-9:
                return k
        except (TypeError, ValueError):
            continue
    return None


def block_sat(blk):
    """sat_frac of a {target: {...}} block (tensor-level: identical over targets)."""
    vals = [float(v["sat_frac"]) for v in blk.values()
            if isinstance(v, dict) and "sat_frac" in v]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(max(vals) - min(vals))


def block_bb(blk, surr):
    """Black-box mean FR (%): mean over targets excluding surrogate itself."""
    vals = [float(v["fr_all"]) for t, v in blk.items()
            if t != surr and isinstance(v, dict) and "fr_all" in v]
    if not vals:
        return None, 0
    return 100.0 * float(np.mean(vals)), len(vals)


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------
def parse_file(fn, eps_list):
    j = json.load(open(fn))
    cfg = j.get("config", {}) or {}
    surr = j.get("surrogate")
    seed = j.get("seed")
    T = cfg.get("steps")
    if T is None:
        m = re.search(r"tsweep(\d+)", os.path.basename(fn))
        T = int(m.group(1)) if m else None
    warnings = []
    if T is None:
        warnings.append(f"{os.path.basename(fn)}: no config.steps and no tsweep<T> tag")
    for k in (j.get("errors") or {}):
        warnings.append(f"{os.path.basename(fn)}: errors[{k}] = {str(j['errors'][k])[:120]}")

    methods = j.get("methods", {})
    m_dir = methods.get("direct")
    m_lws = methods.get("reuse_lws")
    if not m_dir or not m_lws:
        warnings.append(f"{os.path.basename(fn)}: missing methods "
                        f"(direct={bool(m_dir)}, reuse_lws={bool(m_lws)})")
        return [], warnings, (surr, T, seed)

    rows = []
    sat_spread_max = 0.0
    for eps in eps_list:
        kd = find_eps_key(m_dir, eps)
        kl = find_eps_key(m_lws, eps)
        if kd is None or kl is None:
            warnings.append(f"{os.path.basename(fn)}: eps={eps} missing "
                            f"(direct={kd is not None}, reuse_lws={kl is not None})")
            continue
        sd_, sp_d = block_sat(m_dir[kd])
        sw_, sp_l = block_sat(m_lws[kl])
        fd, nd = block_bb(m_dir[kd], surr)
        fw, nw = block_bb(m_lws[kl], surr)
        if sd_ is None or sw_ is None or fd is None or fw is None:
            warnings.append(f"{os.path.basename(fn)}: eps={eps} incomplete block")
            continue
        sat_spread_max = max(sat_spread_max, sp_d or 0.0, sp_l or 0.0)
        rows.append({
            "surrogate": surr, "T": int(T) if T is not None else None,
            "seed": seed, "eps": float(eps),
            "sat_pb": sd_, "sat_w": sw_, "deficit": sw_ - sd_,
            "fr_pb": fd, "fr_w": fw, "dFR": fw - fd,
            "n_tgt_pb": nd, "n_tgt_w": nw,
            "src": os.path.basename(fn),
        })
    if sat_spread_max > 5e-4:
        warnings.append(f"{os.path.basename(fn)}: sat_frac varies across targets "
                        f"by {sat_spread_max:.2e} (expected tensor-level constant)")
    return rows, warnings, (surr, T, seed)


def load_rows(dirs, eps_list):
    rows, warnings = [], []
    inventory = []
    seen = set()
    for d in dirs:
        for fn in sorted(glob.glob(os.path.join(d, "*.json"))):
            base = os.path.basename(fn)
            if base in seen:
                warnings.append(f"duplicate filename ignored: {fn}")
                continue
            seen.add(base)
            try:
                r, w, key = parse_file(fn, eps_list)
            except Exception as exc:
                warnings.append(f"{base}: parse failed: {type(exc).__name__}: {exc}")
                continue
            rows += r
            warnings += w
            inventory.append((base, key))
        # note: non-tsweep json files in the dir are still read (schema check decides)
    return rows, warnings, inventory


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def agg(vals):
    vals = [float(v) for v in vals]
    n = len(vals)
    if n == 0:
        return None
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": s, "vals": vals}


def fmt_ms(a, nd=4, plusminus="±"):
    if not a:
        return "—"
    if a["n"] == 1:
        return f"{a['mean']:.{nd}f}"
    return f"{a['mean']:.{nd}f}{plusminus}{a['sd']:.{nd}f}"


def group_rows(rows, key_fn):
    g = {}
    for r in rows:
        g.setdefault(key_fn(r), []).append(r)
    return g


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def default_dirs():
    cands = [os.path.join(os.getcwd(), "results_tsweep"),
             os.path.join(os.getcwd(), "..", "results_tsweep"),
             os.path.join(HERE, "..", "results_tsweep"),
             os.path.join(HERE, "results_tsweep")]
    for c in cands:
        c = os.path.abspath(c)
        if os.path.isdir(c) and glob.glob(os.path.join(c, "*.json")):
            return [c]
    return [os.path.abspath(cands[2])]


def load_archive(archive_root, surrogate, eps_list):
    """Archived T=200 runs (different protocol -> only a sanity cross-check)."""
    out = {}
    for dname in ("results_fewshot_sota", "results_surr6"):
        d = os.path.join(archive_root, dname)
        if not os.path.isdir(d):
            continue
        for fn in sorted(glob.glob(os.path.join(d, f"*_{surrogate}_seed*.json"))):
            try:
                j = json.load(open(fn))
            except Exception:
                continue
            if j.get("surrogate") != surrogate or j.get("seed") is None:
                continue
            seed = j["seed"]
            md_ = j.get("methods", {})
            for eps in eps_list:
                kd = find_eps_key(md_.get("direct", {}), eps)
                kl = find_eps_key(md_.get("reuse_lws", {}), eps)
                if kd is None or kl is None:
                    continue
                sdp, _ = block_sat(md_["direct"][kd])
                swp, _ = block_sat(md_["reuse_lws"][kl])
                fdp, _ = block_bb(md_["direct"][kd], surrogate)
                fwp, _ = block_bb(md_["reuse_lws"][kl], surrogate)
                if None in (sdp, swp, fdp, fwp):
                    continue
                out.setdefault((surrogate, eps), {}).setdefault(seed, {})[dname] = {
                    "sat_pb": sdp, "sat_w": swp, "fr_pb": fdp, "fr_w": fwp}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", default=None,
                    help="dir(s) with tsweep JSONs (default: auto-detect results_tsweep)")
    ap.add_argument("--extra-dir", action="append", default=[],
                    help="extra dir(s) to merge (e.g. a separate T=200 control run)")
    ap.add_argument("--eps", default="0.1,0.2,0.3")
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--no-archive", action="store_true",
                    help="skip the T=200 archived cross-check")
    ap.add_argument("--archive-root", default=None,
                    help="root containing results_fewshot_sota/ and results_surr6/ "
                         "(default: parent of the tsweep dir)")
    args = ap.parse_args()

    eps_list = [float(x) for x in args.eps.split(",") if x.strip()]
    dirs = args.dir if args.dir else default_dirs()
    dirs = [os.path.abspath(d) for d in dirs] + [os.path.abspath(d) for d in args.extra_dir]

    L = []
    def A(s=""):
        L.append(s)

    A("# T-sweep report: does a longer-horizon per-budget arm close the gap?\n")
    A("Generated by `theory/analyze_tsweep.py`.\n")
    A("Prediction under test (finite-horizon hypothesis): with the SAME script and "
      "only `--steps T` changed, the per-budget arm `direct` should keep saturating "
      "with T, so `sat_pb(T)` ↑, `deficit(T) = sat_w − sat_pb` ↓, and "
      "`Δ_FR(T) = FR(reuse_lws) − FR(direct)` ↓.\n")

    existing = [d for d in dirs
                if os.path.isdir(d) and glob.glob(os.path.join(d, "*.json"))]
    if not existing:
        msg = ("**No results found.** Looked in: " + ", ".join(dirs) + "\n\n"
               "Run `theory/slurm_tsweep.sh` (from the artifact/ root) first; it writes "
               "`results_fewshot_sota_imagenet_tsweep{T}_{S}_seed{seed}.json` "
               "for T∈{200,400,800}, S∈{resnet50,convnext_tiny}.\n")
        print(msg)
        if args.out_md:
            open(args.out_md, "w").write("# T-sweep report\n\n" + msg)
        return

    rows, warnings, inventory = load_rows(existing, eps_list)
    A("Data dirs: " + ", ".join(existing) + "\n")

    if not rows:
        A("**No usable rows parsed.** Warnings:\n")
        for w in warnings:
            A("- " + w)
        out = "\n".join(L)
        print(out)
        if args.out_md:
            open(args.out_md, "w").write(out + "\n")
        return

    surrs = sorted({r["surrogate"] for r in rows})
    Ts = sorted({r["T"] for r in rows if r["T"] is not None})
    eps_all = sorted({r["eps"] for r in rows})

    # ---------------- inventory ----------------
    A("## 0. Inventory\n")
    A(f"- parsed rows: {len(rows)}; surrogates: {', '.join(surrs)}; "
      f"T values: {', '.join(str(t) for t in Ts)}; eps: {', '.join(f'{e:g}' for e in eps_all)}")
    cells = {}
    for r in rows:
        cells.setdefault((r["surrogate"], r["T"]), set()).add(r["seed"])
    for (s, T) in sorted(cells):
        A(f"- {s} T={T}: seeds {sorted(cells[(s, T)])} (n={len(cells[(s, T)])})")
    if warnings:
        A(f"- WARNINGS ({len(warnings)}):")
        for w in warnings[:40]:
            A("  - " + w)
    else:
        A("- no warnings (all blocks complete, sat tensor-level)")
    A("")

    # ---------------- aggregate per (S,T,eps) ----------------
    grp = group_rows(rows, lambda r: (r["surrogate"], r["T"], r["eps"]))
    G = {}
    for k, rs in grp.items():
        G[k] = {
            "n": len(rs),
            "sat_pb": agg([x["sat_pb"] for x in rs]),
            "sat_w": agg([x["sat_w"] for x in rs]),
            "deficit": agg([x["deficit"] for x in rs]),
            "fr_pb": agg([x["fr_pb"] for x in rs]),
            "fr_w": agg([x["fr_w"] for x in rs]),
            "dFR": agg([x["dFR"] for x in rs]),
            "n_pos_dFR": int(sum(1 for x in rs if x["dFR"] > 0)),
            "seeds": sorted({x["seed"] for x in rs}),
        }

    # ---------------- saturation table ----------------
    A("## 1. Saturation: sat_pb vs sat_w, deficit per (S,T,eps)\n")
    A("| surrogate | T | eps | n | sat_pb = direct | sat_w = reuse_lws | deficit = sat_w − sat_pb |")
    A("|---|---|---|---|---|---|---|")
    for s in surrs:
        for T in Ts:
            for e in eps_all:
                g = G.get((s, T, e))
                if not g:
                    continue
                A(f"| {s} | {T} | {e:g} | {g['n']} | {fmt_ms(g['sat_pb'])} | "
                  f"{fmt_ms(g['sat_w'])} | {fmt_ms(g['deficit'])} |")
    A("")

    # ---------------- FR table ----------------
    A("## 2. Black-box FR: FR(lws) − FR(direct) = Δ_FR (pp)\n")
    A("`FR` = 100 × mean over targets excluding the surrogate itself "
      "(4 targets for resnet50, 5 for convnext_tiny; same convention as "
      "make_tables.py::t9_diagonal::bb).\n")
    A("| surrogate | T | eps | n | FR_pb = direct (%) | FR_lws = reuse_lws (%) | "
      "Δ_FR = lws − pb (pp) | #seeds Δ_FR>0 |")
    A("|---|---|---|---|---|---|---|---|")
    for s in surrs:
        for T in Ts:
            for e in eps_all:
                g = G.get((s, T, e))
                if not g:
                    continue
                A(f"| {s} | {T} | {e:g} | {g['n']} | {fmt_ms(g['fr_pb'], 2)} | "
                  f"{fmt_ms(g['fr_w'], 2)} | {fmt_ms(g['dFR'], 2)} | "
                  f"{g['n_pos_dFR']}/{g['n']} |")
    A("")

    # ---------------- trend tables ----------------
    if len(Ts) < 2:
        A("## 3. Trend — NEEDS ≥ 2 T VALUES\n")
        A(f"Only T={Ts} present. Run the other T cells, then re-run this script.\n")
        out = "\n".join(L)
        print(out)
        if args.out_md:
            open(args.out_md, "w").write(out + "\n")
        return

    Tmin, Tmax = Ts[0], Ts[-1]
    A(f"## 3. Trend across T (T = {', '.join(str(t) for t in Ts)}; "
      f"endpoint change = T{Tmax} − T{Tmin})\n")

    def table_for(metric, nd, label, width_note=""):
        A(f"### {label}\n")
        head = "| surrogate | eps | " + " | ".join(f"T={t}" for t in Ts) + \
               f" | mean change ({Tmax}−{Tmin}) | paired-seed change |"
        A(head)
        A("|---|---|" + "|".join(["---"] * len(Ts)) + "|---|---|")
        for s in surrs:
            for e in eps_all:
                vals = []
                ok = True
                for T in Ts:
                    g = G.get((s, T, e))
                    if not g or g[metric] is None:
                        ok = False
                        vals.append("—")
                    else:
                        vals.append(fmt_ms(g[metric], nd))
                if not ok:
                    continue
                # paired seed-level change endpoints
                sd_ = {r["seed"]: r[metric] for r in rows
                       if r["surrogate"] == s and abs(r["eps"] - e) < 1e-9 and r["T"] == Tmin}
                sd2 = {r["seed"]: r[metric] for r in rows
                       if r["surrogate"] == s and abs(r["eps"] - e) < 1e-9 and r["T"] == Tmax}
                common = sorted(set(sd_) & set(sd2))
                chg = [sd2[k] - sd_[k] for k in common]
                cagg = agg(chg)
                chg_s = "—" if cagg is None else fmt_ms(cagg, nd)
                mean_d = G[(s, Tmax, e)][metric]["mean"] - G[(s, Tmin, e)][metric]["mean"]
                A(f"| {s} | {e:g} | " + " | ".join(vals) +
                  f" | {mean_d:+.{nd}f} | {chg_s} |")
        A("")

    table_for("sat_pb", 4, "3a. sat_pb = saturation of the per-budget arm `direct` (expect ↑)")
    table_for("sat_w", 4, "3b. sat_w = saturation of the scale-up arm `reuse_lws` (diagnostic: does it also move with T?)")
    table_for("deficit", 4, "3c. deficit = sat_w − sat_pb (expect ↓)")
    table_for("dFR", 2, "3d. Δ_FR = FR(lws) − FR(direct), pp (expect ↓)")

    # ---------------- directional verdict ----------------
    A("## 4. Prediction test (endpoint T{} → T{})\n".format(Tmin, Tmax))
    checks = {"sat_pb_up": [], "deficit_down": [], "dFR_down": []}
    detail = []
    for s in surrs:
        for e in eps_all:
            if (s, Tmin, e) not in G or (s, Tmax, e) not in G:
                continue
            d_sat = G[(s, Tmax, e)]["sat_pb"]["mean"] - G[(s, Tmin, e)]["sat_pb"]["mean"]
            d_def = G[(s, Tmax, e)]["deficit"]["mean"] - G[(s, Tmin, e)]["deficit"]["mean"]
            d_dfr = G[(s, Tmax, e)]["dFR"]["mean"] - G[(s, Tmin, e)]["dFR"]["mean"]
            checks["sat_pb_up"].append(d_sat > 0)
            checks["deficit_down"].append(d_def < 0)
            checks["dFR_down"].append(d_dfr < 0)
            detail.append((s, e, d_sat, d_def, d_dfr))
    ncell = len(detail)
    A(f"Cells tested: {ncell} (surrogate × eps).  Paired by seed across endpoints.\n")
    for key, label in (("sat_pb_up", "sat_pb(T) increases"),
                       ("deficit_down", "deficit(T) decreases"),
                       ("dFR_down", "Δ_FR(T) decreases")):
        k = sum(checks[key])
        A(f"- **{label}**: {k}/{ncell} cells")
    A("")
    A("| surrogate | eps | Δ sat_pb | Δ deficit | Δ Δ_FR (pp) |")
    A("|---|---|---|---|---|")
    for (s, e, dsat, ddef, ddfr) in detail:
        A(f"| {s} | {e:g} | {dsat:+.4f} | {ddef:+.4f} | {ddfr:+.2f} |")
    A("")
    ok_all = (all(checks["sat_pb_up"]) and all(checks["deficit_down"])
              and all(checks["dFR_down"])) if ncell else False
    sats = [x for x in checks["sat_pb_up"]]
    if ok_all:
        A("**VERDICT: prediction holds in every cell** — sat_pb rises, deficit shrinks, "
          "Δ_FR shrinks with T.\n")
    else:
        A("**VERDICT: prediction is NOT uniform across cells** — see the per-cell "
          "signs above before claiming a finite-horizon explanation.\n")
    A("Caveat on RNG: `--reseed_per_method` was NOT enabled (protocol parity with the "
      "shipped runs).  The `reuse_lws` arm is trained first from `set_seed(seed)`, so "
      "its T=200 batch stream is a prefix of T=400/800 (its T-trajectory is nested, "
      "seed sd across T is not independent); the `direct` arm runs after `lws`, so "
      "its RNG state depends on T (its streams across T are independent, seed-paired "
      "only).  T=200 here is the run produced by this same CLI, not the archived "
      "results_fewshot_sota/ JSONs.\n")

    # ---------------- archive cross-check ----------------
    if not args.no_archive:
        root = args.archive_root or os.path.dirname(existing[0])
        arch = None
        if os.path.isdir(os.path.join(root, "results_fewshot_sota")) or \
           os.path.isdir(os.path.join(root, "results_surr6")):
            arch = {}
            for s in surrs:
                a = load_archive(root, s, eps_all)
                for (ss, e), d in a.items():
                    arch[(ss, e)] = d
        if arch and 200 in Ts:
            A("## 5. Archived T=200 cross-check (sanity only, different RNG protocol)\n")
            A("Archived: `results_fewshot_sota/` (resnet50) and `results_surr6/` "
              "(convnext_tiny), T=200.  These were produced with a different arm order "
              "(`--models auto`, 7 per-eps + 2 reuse arms), so a small shift vs the "
              "tsweep T=200 baseline is expected and is NOT part of Δ(T).\n")
            A("| surrogate | eps | sat_pb archive | sat_pb tsweep T=200 | diff | "
              "FR_pb archive | FR_pb tsweep | diff (pp) |")
            A("|---|---|---|---|---|---|---|---|")
            for s in surrs:
                for e in eps_all:
                    if (s, e) not in arch or (s, 200, e) not in G:
                        continue
                    # average archive over all its seeds
                    seeds_a = sorted(arch[(s, e)])
                    sat_a = float(np.mean([arch[(s, e)][sd][
                        list(arch[(s, e)][sd].keys())[0]]["sat_pb"] for sd in seeds_a]))
                    fr_a = float(np.mean([arch[(s, e)][sd][
                        list(arch[(s, e)][sd].keys())[0]]["fr_pb"] for sd in seeds_a]))
                    g = G[(s, 200, e)]
                    A(f"| {s} | {e:g} | {sat_a:.4f} | {g['sat_pb']['mean']:.4f} | "
                      f"{g['sat_pb']['mean']-sat_a:+.4f} | {fr_a:.2f} | "
                      f"{g['fr_pb']['mean']:.2f} | {g['fr_pb']['mean']-fr_a:+.2f} |")
            A("")

    out = "\n".join(L) + "\n"
    print(out)
    if args.out_md:
        open(args.out_md, "w").write(out)
        print(f"[wrote {args.out_md}]", file=sys.stderr)


if __name__ == "__main__":
    main()
