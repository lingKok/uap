#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_direct_prop.py -- budget-proportional lr schedule diagnostic (last-resort candidate).

Question
--------
Using a fixed Adam lr across eps means the normalized step size eta/eps varies by
3x between eps=0.1 and eps=0.3. Trajectory dumps (theory/TRAJECTORY_dump_report.md)
show that saturation time scales as (eps/eta)^2, so the scale-invariant per-budget
baseline is lr(eps) = lr_w * (eps / eps_w), keeping eta/eps constant.
With eps_w=0.05, lr_w=0.01: lr(eps) = 0.02 / 0.04 / 0.06 for eps = 0.1 / 0.2 / 0.3.

Arms (each arm is reseeded with set_seed(seed) so the comparison isolates the
lr schedule, with 200 steps per budget):
  reuse_lws       : one eps_w run (200 steps, lr=0.01) + linear rescale, 0 extra steps
  direct_lr0.05   : per-budget direct uap_sgd, fixed tuned lr=0.05 (existing baseline)
  direct_prop     : per-budget direct uap_sgd, lr = lr_w * (eps / eps_w) (new arm)

Protocol: ImageNet-mini, k=200, eval_n=2000, eps 0.1/0.2/0.3, seeds 42/1342/2342,
per-surrogate model pool M5/M6 as in slurm_direct_prop.sh.
No existing result directory is overwritten: writes to results_direct_prop/ by default.

Usage (meta_uap root):
  SURROGATES="resnet50" SEEDS="42" OUT_DIR=results_direct_prop_smoke \
    sbatch --exclude=g0054 slurm_direct_prop.sh
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from models import create_all_imagenet_models
from utils.data import get_imagenet_mini_samples
from experiments import uap_sgd
from utils.losses import clamp_uap
from fewshot_uap_method import eval_on_models


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_seed(a, surrogate, seed, device, names):
    set_seed(seed)
    models = create_all_imagenet_models(names)
    for n in names:
        models[n] = models[n].to(device).eval()

    many_imgs, many_lbls = get_imagenet_mini_samples(
        num_samples=a.many, split="train", image_size=224, seed=100)
    eval_imgs, eval_lbls = get_imagenet_mini_samples(
        num_samples=a.eval_n, split="val", image_size=224, seed=42)
    eb = a.eval_batch if a.eval_batch > 0 else 64
    few_imgs, few_lbls = many_imgs[:a.few_k], many_lbls[:a.few_k]
    model = models[surrogate]
    targets = [float(e) for e in a.eps_targets.split(",") if e.strip()]
    arm_names = ["reuse_lws", "direct_lr0.05", "direct_prop"]

    result = {
        "surrogate": surrogate, "seed": seed, "config": vars(a),
        "targets": names, "methods": {}, "meta": {}, "errors": {},
        "lr_schedule": {f"{t:.2f}": a.lr_w * (t / a.eps_w) for t in targets},
    }
    for k in arm_names:
        result["methods"][k] = {}

    def _eval_and_log(arm, tgt, uap, train_s):
        res = eval_on_models(uap, tgt, models, eval_imgs, eval_lbls, eb)
        result["methods"][arm][str(tgt)] = res
        bb = [v["fr_all"] for k, v in res.items() if k != surrogate]
        print(f"[{surrogate}] seed{seed} {arm} eps={tgt:.2f} "
              f"黑盒FR={100 * np.mean(bb):.1f} "
              f"白盒FR={100 * res[surrogate]['fr_all']:.1f} "
              f"sat={res[surrogate]['sat_frac']:.3f} ({train_s:.0f}s)", flush=True)

    # ---- 1) reuse_lws: one eps_w run, rescale to each target ----
    set_seed(seed)
    t0 = time.time()
    uap_w = uap_sgd(model, few_imgs, few_lbls, a.eps_w, steps=a.steps, lr=a.lr)
    result["meta"]["reuse_lws_train_s"] = time.time() - t0
    result["meta"]["reuse_lws_n_train_runs"] = 1
    for tgt in targets:
        uap_t = clamp_uap(uap_w * (tgt / a.eps_w), tgt)
        _eval_and_log("reuse_lws", tgt, uap_t, 0.0)

    # ---- 2) direct_lr0.05: fixed tuned lr across budgets ----
    set_seed(seed)
    t_direct = 0.0
    for tgt in targets:
        t0 = time.time()
        uap = uap_sgd(model, few_imgs, few_lbls, tgt, steps=a.steps, lr=a.fixed_lr)
        t_direct += time.time() - t0
        _eval_and_log("direct_lr0.05", tgt, uap, time.time() - t0)
    result["meta"]["direct_lr0.05_train_s"] = t_direct
    result["meta"]["direct_lr0.05_n_train_runs"] = len(targets)

    # ---- 3) direct_prop: lr(eps) = lr_w * (eps / eps_w) ----
    set_seed(seed)
    t_prop = 0.0
    for tgt in targets:
        lr_t = a.lr_w * (tgt / a.eps_w)
        t0 = time.time()
        uap = uap_sgd(model, few_imgs, few_lbls, tgt, steps=a.steps, lr=lr_t)
        t_prop += time.time() - t0
        _eval_and_log("direct_prop", tgt, uap, time.time() - t0)
    result["meta"]["direct_prop_train_s"] = t_prop
    result["meta"]["direct_prop_n_train_runs"] = len(targets)

    model.cpu()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--surrogate", default="resnet50")
    p.add_argument("--models", default="resnet50,vgg16_bn,resnet101,mobilenet_v2,vit_b_16")
    p.add_argument("--eps_targets", default="0.1,0.2,0.3")
    p.add_argument("--eps_w", type=float, default=0.05)
    p.add_argument("--few_k", type=int, default=200)
    p.add_argument("--many", type=int, default=2000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.01, help="eps_w run Adam lr")
    p.add_argument("--lr_w", type=float, default=0.01, help="base lr for proportional schedule")
    p.add_argument("--fixed_lr", type=float, default=0.05, help="fixed tuned lr baseline")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seeds", default="42,1342,2342")
    p.add_argument("--eval_n", type=int, default=2000)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--out_dir", default="results_direct_prop")
    args = p.parse_args()

    if args.lr != args.lr_w:
        raise ValueError("--lr and --lr_w must match for the invariant to hold")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; aborting instead of falling back to CPU")
    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [m.strip() for m in args.models.split(",") if m.strip()]

    print(f"[direct_prop] surrogate={args.surrogate} seeds={args.seeds} "
          f"eps_w={args.eps_w} lr_w={args.lr_w} fixed_lr={args.fixed_lr} "
          f"models={names} out={out_dir}", flush=True)

    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        res = run_seed(args, args.surrogate, seed, device, names)
        path = out_dir / f"results_direct_prop_imagenet_{args.surrogate}_seed{seed}.json"
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"[保存] {path}", flush=True)


if __name__ == "__main__":
    main()
