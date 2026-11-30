#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_scaleup_opt.py — 把「原语」与「优化器」分开：算对角元。

对角元定义（对每个优化器 O、预算 ε）：

    Δ(O, ε) = FR[ scale-up(O) ]  −  FR[ per-eps(O) ]

两条臂用的是**同一个优化器**、同一份 few-shot 数据、同一个 ε 球、同样的步数与 lr，
唯一差别是「训 1 次再缩放」还是「按 ε 训 3 次」。因此 Δ 里不含优化器差，
只剩部署策略本身——这正是审稿 M2 要求单独列出的量。

口径与 make_tables.py 完全一致：
  FR = 白盒 surrogate 之外 4 个 target 的均值（black-box mean），
  再对 3 surrogate × 3 seed 取平均；配对 Δ 按 (surrogate, seed) 对齐后取均值。

噪声对照：results_scaleup_opt/*.json 的 ["control"][O] 是逐预算臂在同 seed 下
重跑一遍的结果，用它与归档值相减得到 run-to-run 噪声，用来判断 |Δ| 是否
真的超出 1.2pp 跨任务复现地板，而不是被重跑噪声填满。

用法：python analyze_scaleup_opt.py
输出：终端表 + analysis_scaleup_opt.md + analysis_scaleup_opt.json
"""
import glob
import json
from pathlib import Path

import numpy as np

IMAGENET_MODELS = ["resnet50", "vgg16_bn", "resnet101", "mobilenet_v2", "vit_b_16"]
SURR = ["resnet50", "resnet101", "vit_b_16"]
SEEDS = [42, 1342, 2342]
EPS = [0.1, 0.2, 0.3]
FLOOR = 1.2  # pp，跨任务复现地板

# 优化器显示名。lws = 既有 scale-up(SGD)，tsc = 既有 scale-up(TSC)
DISPLAY = {
    "lws": "Scale-up (SGD)",
    "tsc": "Scale-up (TSC)",
    "uap2017": "Scale-up (UAP'17)",
    "ffa": "Scale-up (FFA)",
    "ssa_energy": "Scale-up (GDUAP)",
    "dmuap": "Scale-up (DM-UAP)",
}
ORDER = ["lws", "tsc", "uap2017", "ffa", "ssa_energy", "dmuap"]


def load_dir(pattern):
    runs = {}
    for f in glob.glob(pattern):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if j.get("surrogate") in SURR and j.get("seed") in SEEDS:
            runs[(j["surrogate"], j["seed"])] = j
    return runs


def bb_of(block, e, surr):
    """block: {model: {fr_all, sat_frac}} → 黑盒均值（排除 surrogate 自身）。"""
    vals = [block[t]["fr_all"] for t in IMAGENET_MODELS if t != surr and t in block]
    return float(np.nanmean(vals)) if vals else np.nan


def pull(j, key, e, where="methods"):
    src = j.get(where, {})
    if key not in src or str(e) not in src[key]:
        return np.nan
    return bb_of(src[key][str(e)], e, j["surrogate"])


def cell(new_runs, arch_runs, opt, e):
    """返回 (scale-up 均值, per-eps 均值, 配对 Δ 数组, {surrogate: Δ})。"""
    su, pe, ds, per_s = [], [], [], {}
    for k in sorted(set(new_runs) & set(arch_runs)):
        a = pull(new_runs[k], f"reuse_{opt}", e)
        b = pull(arch_runs[k], opt, e)
        if np.isnan(a) or np.isnan(b):
            continue
        su.append(a)
        pe.append(b)
        ds.append(a - b)
        per_s.setdefault(k[0], []).append(a - b)
    per_s = {s: float(np.mean(v)) * 100 for s, v in per_s.items()}
    return (float(np.mean(su)) * 100 if su else np.nan,
            float(np.mean(pe)) * 100 if pe else np.nan,
            np.array(ds) * 100, per_s)


def _clean(o):
    """把 NaN/Inf 换成 None，保证落盘的是严格 JSON（下游 json.load 之外的工具不会噎住）。"""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def main():
    new_runs = load_dir("results_scaleup_opt/*.json")
    arch_runs = load_dir("results_fewshot_sota/*.json")
    if not new_runs:
        raise SystemExit("results_scaleup_opt/ 里没有可用的 json——先跑 slurm_scaleup_opt.sh")

    print(f"scale-up 臂：{len(new_runs)} 个 (surrogate,seed) 组合"
          f"（期望 {len(SURR)*len(SEEDS)}）")
    print(f"归档逐预算臂：{len(arch_runs)} 个")
    if len(new_runs) < len(SURR) * len(SEEDS):
        print("!! 警告：新臂不齐，下面的均值是在不完整样本上算的")

    ops = [o for o in ORDER
           if any(f"reuse_{o}" in j.get("methods", {}) for j in new_runs.values())]

    out = {"floor_pp": FLOOR, "eps": EPS, "optimizers": {}, "control": {},
           "n_runs": len(new_runs), "n_archived": len(arch_runs)}

    print()
    print("=" * 88)
    print("对角元 Δ(O,ε) = FR[scale-up(O)] − FR[per-eps(O)]   同优化器、同预算、只差部署方式")
    print("（单位 pp；负数=缩放不如重训，正数=缩放更好；|Δ|≤1.2 读作打平）")
    print("=" * 88)
    hdr = f"{'optimizer':22s}" + "".join(f"{'ε='+str(e):>26s}" for e in EPS)
    print(hdr)
    print(f"{'':22s}" + "".join(f"{'scaleup / pereps / Δ':>26s}" for _ in EPS))
    print("-" * 88)

    for o in ops:
        row = {}
        cells_txt = ""
        for e in EPS:
            su, pe, d, per_s = cell(new_runs, arch_runs, o, e)
            row[str(e)] = {"scaleup": su, "pereps": pe,
                           "delta": float(d.mean()) if len(d) else np.nan,
                           "delta_cells": [float(x) for x in d],
                           "per_surrogate": per_s}
            dm = float(d.mean()) if len(d) else float("nan")
            mark = "" if abs(dm) <= FLOOR else ("↑" if dm > 0 else "↓")
            cells_txt += f"{su:8.1f} /{pe:7.1f} /{dm:+6.1f}{mark:1s}   "
        out["optimizers"][o] = row
        print(f"{DISPLAY.get(o, o):22s}{cells_txt}")

    # ---- 噪声对照：control(O) − 归档 per-eps(O) ----
    ctrl = {}
    for k, j in new_runs.items():
        for o, blk in j.get("control", {}).items():
            for e in EPS:
                if str(e) not in blk:
                    continue
                a = bb_of(blk[str(e)], e, k[0])
                b = pull(arch_runs.get(k, {}), o, e)
                if not np.isnan(a) and not np.isnan(b):
                    ctrl.setdefault(o, {}).setdefault(str(e), []).append(a - b)
    if ctrl:
        print("-" * 88)
        print("噪声对照 Δ_noise = FR[contemp per-eps 重跑] − FR[归档 per-eps]（应为 0 附近）")
        for o, d in ctrl.items():
            txt = ""
            for e in EPS:
                v = np.array(d.get(str(e), [])) * 100
                txt += f"{v.mean():+6.1f}   " if len(v) else "   --   "
                out["control"].setdefault(o, {})[str(e)] = {
                    "mean_pp": float(v.mean()) if len(v) else None,
                    "abs_max_pp": float(np.abs(v).max()) if len(v) else None,
                    "n": int(len(v))}
            print(f"{DISPLAY.get(o, o):22s}{txt}")

    # ---- 判据 ----
    deltas = [abs(out["optimizers"][o][str(e)]["delta"])
              for o in out["optimizers"] for e in EPS
              if not np.isnan(out["optimizers"][o][str(e)]["delta"])]
    n_all = len(deltas)
    n_tie = sum(1 for d in deltas if d <= FLOOR)
    out["n_cells"] = n_all
    out["n_ties"] = n_tie
    out["abs_delta_max"] = float(max(deltas)) if deltas else None
    out["abs_delta_median"] = float(np.median(deltas)) if deltas else None

    print("=" * 88)
    print(f"|Δ| ≤ {FLOOR}pp 的格子：{n_tie}/{n_all}；|Δ| 中位数 "
          f"{out['abs_delta_median']:.2f}pp，最大 {out['abs_delta_max']:.2f}pp")

    if deltas and n_tie == n_all:
        verdict = ("全部打平：在所有被测优化器上，scale-up 与逐预算重训的 FR 都在 "
                   f"{FLOOR}pp 地板内。原语本身不改变 FR，"
                   "此前记在部署策略账上的增益属于优化器。")
    elif deltas and n_tie >= 0.75 * n_all:
        verdict = (f"多数打平（{n_tie}/{n_all}）：原语在多数优化器×预算上不改变 FR，"
                   "少数越界格子在正文逐格披露，不外推。")
    else:
        verdict = (f"多数越界（{n_tie}/{n_all} 打平）：原语的效应依赖优化器，"
                   "不能作单一常数报告；按 (optimizer, budget) 二维陈述。")
    out["verdict"] = verdict
    print(verdict)
    print("=" * 88)

    Path("analysis_scaleup_opt.json").write_text(
        json.dumps(_clean(out), indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- markdown ----
    lines = ["# scale-up × 优化器：对角元", "",
             f"- 新臂：{len(new_runs)} 个 (surrogate,seed)；归档：{len(arch_runs)} 个",
             f"- 判据：|Δ| ≤ {FLOOR}pp 读作打平", "",
             "| optimizer | " + " | ".join(f"ε={e}" for e in EPS) + " |",
             "|---|" + "---|" * len(EPS)]
    for o in ops:
        cells = []
        for e in EPS:
            r = out["optimizers"][o][str(e)]
            cells.append(f"{r['scaleup']:.1f} / {r['pereps']:.1f} / {r['delta']:+.1f}")
        lines.append(f"| {DISPLAY.get(o, o)} | " + " | ".join(cells) + " |")
    lines += ["", "格内为 `scale-up / per-eps / Δ`（%）。", "",
              f"**结论**：{verdict}", ""]
    if ctrl:
        lines += ["## 噪声对照", "", "| optimizer | " +
                  " | ".join(f"ε={e}" for e in EPS) + " |", "|---|" + "---|" * len(EPS)]
        for o, d in out["control"].items():
            cells = [f"{d[str(e)]['mean_pp']:+.1f}" if d.get(str(e), {}).get("mean_pp") is not None
                     else "--" for e in EPS]
            lines.append(f"| {DISPLAY.get(o, o)} | " + " | ".join(cells) + " |")
        lines += ["", "格内为 `control − archived`（%），应贴近 0；它给出 Δ 的噪声底。", ""]
    Path("analysis_scaleup_opt.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n[保存] analysis_scaleup_opt.json / analysis_scaleup_opt.md")


if __name__ == "__main__":
    main()
