#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_figures.py — 论文图（英文标签，PDF 输出，投稿可用）。

fig1: clip-frac vs clip-down 劣化散点（机制二的视觉证据）。
  x = clip_frac（被截断坐标比例，clipdown json delta_stats）
  y = FR 劣化 = per-eps FR − clipdown FR（黑盒均值，正=劣化）
  每点 = 一个 (surrogate, seed, method, eps=0.1) 运行单元。
  预期形态：direct 高劣化/低 clip_frac，tsc 低劣化/高 clip_frac ——
  说明破坏力在方向质量而非截断量。
"""
import glob
import json
import os
import sys

import numpy as np

EPS = [0.1, 0.2, 0.3]
IMAGENET_MODELS = ["resnet50", "vgg16_bn", "resnet101", "mobilenet_v2", "vit_b_16"]
METHOD_STYLE = {
    "direct": dict(label="Direct (SGD)", color="#d62728", marker="o"),
    "tsc": dict(label="TSC-UAP", color="#1f77b4", marker="s"),
    "uap2017": dict(label="UAP 2017", color="#2ca02c", marker="^"),
    "dmuap": dict(label="DM-UAP", color="#9467bd", marker="D"),
}


def load(d):
    out = {}
    for f in glob.glob(f"{d}/*.json"):
        j = json.load(open(f))
        out[(j["surrogate"], j["seed"])] = j
    return out


def bb_sota(j, m, e):
    src = j["methods"]
    v = [src[m][str(e)][t]["fr_all"] for t in IMAGENET_MODELS if t != j["surrogate"]]
    return float(np.nanmean(v))


def bb_cd(j, m, e):
    v = [j["methods"][m][str(e)][t]["fr_all"] for t in IMAGENET_MODELS if t != j["surrogate"]]
    return float(np.nanmean(v))


def fig_clipfrac(runs_sota, runs_cd, outpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, st in METHOD_STYLE.items():
        xs, ys = [], []
        for k in sorted(set(runs_sota) & set(runs_cd)):
            js, jc = runs_sota[k], runs_cd[k]
            if m not in js["methods"] or m not in jc["methods"]:
                continue
            for e in EPS:
                cf = jc.get("delta_stats", {}).get(f"{m}@{e}", {}).get("clip_frac")
                if cf is None:
                    continue
                xs.append(100 * cf)
                # signed as in Table 12: Delta = clip-down minus per-eps retraining
                ys.append(100 * (bb_cd(jc, m, e) - bb_sota(js, m, e)))
        ax.scatter(xs, ys, s=28, alpha=0.75, color=st["color"],
                   marker=st["marker"], label=st["label"], edgecolors="none")
    ax.set_xlabel("Clipped coordinate fraction (\\%)", fontsize=10)
    ax.set_ylabel("$\\Delta$FR of clip-down vs. retraining (pp; $<0$ worse)", fontsize=9.5)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    fig.savefig(outpath.replace(".pdf", ".png"), dpi=200)
    print(f"[写入] {outpath}")


def fig_deploy_vs_retrain(runs_sota, runs_cd, outpath):
    """逐预算比较两种 budget-agnostic 部署策略相对 per-eps 重训的 FR 变化。

    Δ = method − 重训（与 Table 4 同约定）：正 = FR 更高 = 比重训强，负 = 更差。
    clip-down 在 0.3 训练后裁剪；scale-up 在 0.05 训练后线性放大。两者都只
    训练 1 次，与 3 次重训对比，训练次数严格对齐。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [("direct", "reuse_lws", "SGD (Direct)"), ("tsc", "reuse_tsc", "TSC-UAP")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    width = 0.36
    xpos = np.arange(len(EPS))
    for ax, (base, sc, title) in zip(axes, pairs):
        d_cd, d_su, e_cd, e_su = [], [], [], []
        for e in EPS:
            cd_v, su_v = [], []
            for k in sorted(set(runs_sota) & set(runs_cd)):
                js, jc = runs_sota[k], runs_cd[k]
                if base not in js["methods"] or base not in jc["methods"]:
                    continue
                ref = bb_sota(js, base, e)
                cd_v.append(100 * (bb_cd(jc, base, e) - ref))
                if sc in js["methods"]:
                    su_v.append(100 * (bb_sota(js, sc, e) - ref))
            d_cd.append(np.mean(cd_v) if cd_v else np.nan)
            e_cd.append(np.std(cd_v, ddof=1) if len(cd_v) > 1 else 0.0)
            d_su.append(np.mean(su_v) if su_v else np.nan)
            e_su.append(np.std(su_v, ddof=1) if len(su_v) > 1 else 0.0)
        ax.bar(xpos - width / 2, d_cd, width, yerr=e_cd, capsize=2, color="#9e9e9e",
               edgecolor="black", lw=0.4, label="Clip-down")
        ax.bar(xpos + width / 2, d_su, width, yerr=e_su, capsize=2, color="#1f77b4",
               edgecolor="black", lw=0.4, label="Scale-up (ours)")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{e:.1f}" for e in EPS], fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Deployment budget $\\epsilon$", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
    axes[0].set_ylabel("$\\Delta$FR vs. per-$\\epsilon$ retraining (pp; $>0$ better)",
                       fontsize=9)
    axes[0].text(0.03, 0.93, "better $\\uparrow$", transform=axes[0].transAxes,
                 fontsize=7.5, color="#1f77b4", ha="left", va="top")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left",
                   bbox_to_anchor=(0.02, 0.02))
    fig.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    fig.savefig(outpath.replace(".pdf", ".png"), dpi=200)
    print(f"[写入] {outpath}")


def fig_diag_heat(outpath):
    """The 108 cells behind tab:diagonal, unaggregated.

    Rows = surrogate, columns = optimizer x budget, entry = scale-up minus
    per-budget retraining of the same optimizer (pp). Reads the three data
    directories that tab:diagonal merges, so the two artifacts cannot drift.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    su = {}
    for d in ("results_fewshot_sota", "results_scaleup_opt", "results_surr6"):
        for f in glob.glob(os.path.join(d, "*.json")):
            j = json.load(open(f))
            k = (j["surrogate"], j["seed"])
            su.setdefault(k, {})
            for m, v in j.get("methods", {}).items():
                su[k].setdefault(m, v)

    surs = ["resnet50", "resnet101", "vit_b_16",
            "vgg16_bn", "mobilenet_v2", "convnext_tiny"]
    name = {"resnet50": "ResNet-50", "resnet101": "ResNet-101",
            "vit_b_16": "ViT-B/16", "vgg16_bn": "VGG-16-BN",
            "mobilenet_v2": "MobileNet-V2", "convnext_tiny": "ConvNeXt-T"}
    opts = [("uap2017", "uap2017", "UAP'17"), ("ffa", "ffa", "FFA"),
            ("ssa_energy", "ssa_energy", "GDUAP"), ("dmuap", "dmuap", "DM-UAP"),
            ("lws", "direct", "SGD"), ("tsc", "tsc", "TSC-UAP")]

    def bb(blk, s):
        return float(np.mean([blk[t]["fr_all"] for t in blk if t != s])) * 100

    M = np.full((len(surs), len(opts) * len(EPS)), np.nan)
    for i, s in enumerate(surs):
        for j, (o, p, _) in enumerate(opts):
            for c, e in enumerate(EPS):
                ds = []
                for sd in (42, 1342, 2342):
                    k = (s, sd)
                    if k not in su:
                        continue
                    a, b = su[k].get(f"reuse_{o}"), su[k].get(p)
                    if not a or not b:
                        continue
                    ds.append(bb(a[str(e)], s) - bb(b[str(e)], s))
                if ds:
                    M[i, j * len(EPS) + c] = np.mean(ds)
    assert not np.isnan(M).any(), "diag heatmap: missing cells"

    ncol = M.shape[1]
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-14.0, vmax=50.0)
    im = ax.imshow(M, cmap="RdBu", norm=norm, aspect="auto")
    # group separators
    for j in range(len(opts) + 1):
        ax.axvline(j * len(EPS) - 0.5, color="black", lw=1.0)
    ax.axhline(len(surs) / 2 - 0.5, color="black", lw=0.6, ls=(0, (3, 2)))
    for i in range(M.shape[0]):
        for j in range(ncol):
            v = M[i, j]
            v = 0.0 if abs(v) < 0.05 else v      # no "-0.0" in the annotations
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=5.6,
                    fontweight="bold" if abs(v) > 1.2 else "normal",
                    color="white" if abs(v) > 26 else "black")
    ax.set_yticks(range(len(surs)))
    ax.set_yticklabels([name[s] for s in surs], fontsize=7.4)
    ax.set_xticks([j * len(EPS) + 1 for j in range(len(opts))])
    ax.set_xticklabels([lbl for _, _, lbl in opts], fontsize=7.4)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.022,
                      ticks=[-12, -6, 0, 15, 30, 45])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("$\\Delta$ (pp)", fontsize=7)
    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath)
    fig.savefig(outpath.replace(".pdf", ".png"), dpi=220)
    print(f"[写入] {outpath}  cells={M.size} "
          f"range {M.min():+.1f}..{M.max():+.1f} "
          f"pos {(M > 0).sum()} neg {(M < 0).sum()}")
    return M


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else (
        "paper/figs" if os.path.isdir("paper/figs") else "overleaf/figs")
    runs_sota = load("results_fewshot_sota")
    runs_cd = load("results_clipdown")
    print(f"sota={len(runs_sota)} clipdown={len(runs_cd)}")
    if runs_sota and runs_cd:
        fig_clipfrac(runs_sota, runs_cd, os.path.join(outdir, "clipfrac_scatter.pdf"))
        fig_deploy_vs_retrain(runs_sota, runs_cd,
                              os.path.join(outdir, "deploy_vs_retrain.pdf"))
    if len(glob.glob("results_surr6/*.json")) == 9:
        fig_diag_heat(os.path.join(outdir, "diag_heat.pdf"))


if __name__ == "__main__":
    main()
