#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_defense_axis.py -- C1: is a single-budget UAP adversarial-training defence
budget-local?

WHAT IT DOES (all in one process, one config = one (arch, eps_tr, seed) slice):
  1. load a TRAINED CIFAR-10 classifier from checkpoints/{arch}.pt
     (checkpoints are the same trained models the paper's CIFAR numbers use;
      NEVER use a freshly-initialised model here -- the CIFAR control in
      results_cifar_control/ is on random weights, see note in the design md).
  2. evaluate the undefended model along the budget axis:
     eps in EPS_LIST, attacker = per-eps UAP (`uap_sgd`, STEPS, lr=LR).
  3. build a UAP adversarial-training defence at eps_tr:
     - bank of K UAPs at eps_tr (from the current model), refreshed every
       REFRESH epochs;
     - every training batch gets one random bank member added (x + uap) --
       standard universal adversarial training (Shafahi et al. 2020);
     - fine-tune with SGD on the full CIFAR-10 train loader.
  4. evaluate the defended model on the same axis (same attackers).
  5. ALSO evaluate with the ONE-RUN scale-up attacker (one UAP at eps_w,
     rescaled to each eps) -- to check whether a single attack training
     covers the whole axis (H2).

OUTPUT: results_defense/defense_{arch}_epstr{eps_tr}_seed{seed}.json
        baseline/defended x {per-eps attacker, scale-up attacker}
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import Config
from models import create_model
from utils.data import get_cifar10_samples, get_cifar10_loaders
from experiments import uap_sgd, compute_metrics
from utils.losses import clamp_uap


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(arch, cfg, device):
    """create_model + LOAD the trained checkpoint (raises if missing)."""
    model = create_model(arch, cfg.num_classes, cfg.image_size)
    ck = Path(cfg.save_dir) / f"{arch}.pt"
    if not ck.exists():
        raise FileNotFoundError(f"missing CIFAR checkpoint: {ck}")
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    return model.to(device)


def eval_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
              eps_list, steps, lr, batch, eval_bs):
    """per-eps attacker -> metrics for every eps."""
    model.eval()
    out = {}
    for eps in eps_list:
        u = uap_sgd(model, few_imgs, few_lbls, eps, steps=steps, lr=lr, batch_size=batch)
        m = compute_metrics(model, u, ev_imgs, ev_lbls, batch_size=eval_bs)
        m["sat"] = float((u.abs() >= eps - 1e-4).float().mean().item())
        out[f"{eps:g}"] = m
    return out


def eval_scaleup_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
                      eps_list, eps_w, steps, lr, batch, eval_bs):
    """ONE attack training at eps_w -> rescaled to every eps -> metrics."""
    model.eval()
    u_w = uap_sgd(model, few_imgs, few_lbls, eps_w, steps=steps, lr=lr, batch_size=batch)
    out = {}
    for eps in eps_list:
        u = clamp_uap(u_w * (eps / eps_w), eps)
        m = compute_metrics(model, u, ev_imgs, ev_lbls, batch_size=eval_bs)
        m["sat"] = float((u.abs() >= eps - 1e-4).float().mean().item())
        out[f"{eps:g}"] = m
    return out


def make_bank(model, few_imgs, few_lbls, eps_tr, k, steps, lr, batch):
    """K independent UAPs at eps_tr from the current model."""
    model.eval()
    us = [uap_sgd(model, few_imgs, few_lbls, eps_tr, steps=steps, lr=lr, batch_size=batch).detach()
          for _ in range(k)]
    return torch.stack(us)            # [K, C, H, W]


def uap_at(model, train_loader, bank, few_imgs, few_lbls, eps_tr,
           epochs, at_lr, device, refresh, k, steps, lr, batch, tag=""):
    """Universal adversarial training: add a random bank member to every batch."""
    model.train()
    opt = optim.SGD(model.parameters(), lr=at_lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ce = nn.CrossEntropyLoss()
    K = bank.shape[0]
    bank = bank.to(device)
    for ep in range(epochs):
        if refresh and ep > 0 and ep % refresh == 0:
            bank = make_bank(model, few_imgs, few_lbls, eps_tr, k, steps, lr, batch).to(device)
            model.train()
            K = bank.shape[0]
        t0 = time.time(); tot = 0.0; nb = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            j = random.randrange(K)
            x_adv = (x + bank[j]).clamp(0, 1)
            opt.zero_grad()
            loss = ce(model(x_adv), y)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        sched.step()
        print(f"  [{tag}] epoch {ep+1}/{epochs}  loss {tot/max(nb,1):.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--eps_tr", type=float, required=True, help="training budget of the defence")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--at_lr", type=float, default=0.01)
    ap.add_argument("--bank_k", type=int, default=4)
    ap.add_argument("--refresh", type=int, default=5)
    ap.add_argument("--eps_list", default="0.05,0.1,0.2,0.3")
    ap.add_argument("--eps_w", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--batch_train", type=int, default=256)
    ap.add_argument("--few_k", type=int, default=200)
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--eval_bs", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", default="results_defense")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1; args.eval_n = 256; args.steps = 20

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    eps_list = [float(x) for x in args.eps_list.split(",") if x.strip()]

    # ---- data (same split convention as run_cifar_control) ----
    few_imgs, few_lbls = get_cifar10_samples(cfg.data_root, num_samples=args.few_k,
                                             split="train", seed=100)
    ev_imgs, ev_lbls = get_cifar10_samples(cfg.data_root, num_samples=args.eval_n,
                                           split="test", seed=42)
    few_imgs, few_lbls = few_imgs.to(device), few_lbls.to(device)
    ev_imgs, ev_lbls = ev_imgs.to(device), ev_lbls.to(device)

    out = {"dataset": "cifar10", "arch": args.arch, "seed": args.seed,
           "eps_tr": args.eps_tr, "config": vars(args),
           "baseline": {}, "defended": {},
           "baseline_scaleup": {}, "defended_scaleup": {}}

    # ---- 1) undefended baseline on the axis ----
    base = load_model(args.arch, cfg, device).eval()
    t0 = time.time()
    out["baseline"] = eval_axis(base, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                eps_list, args.steps, args.lr, args.batch, args.eval_bs)
    out["baseline_scaleup"] = eval_scaleup_axis(base, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                                eps_list, args.eps_w, args.steps, args.lr,
                                                args.batch, args.eval_bs)
    print(f"[baseline] axis eval done ({time.time()-t0:.0f}s) "
          f"clean_acc={out['baseline'][f'{eps_list[0]:g}']['clean_acc']:.4f}", flush=True)

    # ---- 2) UAP adversarial training at eps_tr ----
    model = load_model(args.arch, cfg, device)
    bank = make_bank(model, few_imgs, few_lbls, args.eps_tr, args.bank_k,
                     args.steps, args.lr, args.batch)
    train_loader, _ = get_cifar10_loaders(cfg.data_root, batch_size=args.batch_train,
                                          num_workers=args.num_workers)
    t0 = time.time()
    model = uap_at(model, train_loader, bank, few_imgs, few_lbls, args.eps_tr,
                   args.epochs, args.at_lr, device, args.refresh,
                   args.bank_k, args.steps, args.lr, args.batch,
                   tag=f"{args.arch}@eps_tr={args.eps_tr:g}")
    print(f"[AT eps_tr={args.eps_tr:g}] training done ({time.time()-t0:.0f}s)", flush=True)

    # ---- 3) defended model on the axis ----
    out["defended"] = eval_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                eps_list, args.steps, args.lr, args.batch, args.eval_bs)
    out["defended_scaleup"] = eval_scaleup_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                                eps_list, args.eps_w, args.steps, args.lr,
                                                args.batch, args.eval_bs)

    print("\n  eps | baseline FR | defended FR  (per-eps attacker)")
    for k in out["baseline"]:
        print("  %-4s |   %.3f     |   %.3f" % (k, out["baseline"][k]["fr_all"],
                                                 out["defended"][k]["fr_all"]))

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fn = Path(args.out_dir) / f"defense_{args.arch}_epstr{args.eps_tr:g}_seed{args.seed}.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", fn)


if __name__ == "__main__":
    main()
