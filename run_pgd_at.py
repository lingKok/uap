#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_pgd_at.py -- C1-b: PGD adversarial training (second defence family) on CIFAR-10.

Standard PGD-AT (Madry et al. 2018): for every batch, 7-step PGD on the CE loss
(random start, step = eps/4), then one SGD step on that adversarial batch.
Train at eps_tr; evaluate along the budget axis with the per-eps UAP attacker
(the same axis as run_defense_axis.py).

Purpose: is the "budget-local defence" finding specific to UAP-AT, or does a
standard gradient-based adversarial-training defence show the same profile?

Output: results_defense_pgd/pgdat_{arch}_epstr{eps_tr}_seed{seed}.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from config import Config
from models import create_model
from utils.data import get_cifar10_samples, get_cifar10_loaders
from experiments import uap_sgd, compute_metrics


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(arch, cfg, device):
    model = create_model(arch, cfg.num_classes, cfg.image_size)
    ck = Path(cfg.save_dir) / f"{arch}.pt"
    if not ck.exists():
        raise FileNotFoundError(f"missing CIFAR checkpoint: {ck}")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False))
    return model.to(device)


def eval_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls, eps_list,
              steps, lr, batch, eval_bs):
    model.eval()
    out = {}
    for eps in eps_list:
        u = uap_sgd(model, few_imgs, few_lbls, eps, steps=steps, lr=lr, batch_size=batch)
        m = compute_metrics(model, u, ev_imgs, ev_lbls, batch_size=eval_bs)
        m["sat"] = float((u.abs() >= eps - 1e-4).float().mean().item())
        out[f"{eps:g}"] = m
    return out


def pgd_attack(model, x, y, eps, steps, step):
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1).detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        g = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            x_adv = (x_adv + step * g.sign())
            x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
        x_adv = x_adv.detach()
    return x_adv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--eps_tr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pgd_steps", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--at_lr", type=float, default=0.01)
    ap.add_argument("--eps_list", default="0.03,0.05,0.1,0.2,0.3")
    ap.add_argument("--steps", type=int, default=200, help="UAP attacker steps (eval)")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--batch_train", type=int, default=256)
    ap.add_argument("--few_k", type=int, default=200)
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--eval_bs", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", default="results_defense_pgd")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1; args.eval_n = 256; args.steps = 20

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    eps_list = [float(x) for x in args.eps_list.split(",") if x.strip()]
    step = args.eps_tr / 4.0

    few_imgs, few_lbls = get_cifar10_samples(cfg.data_root, num_samples=args.few_k, split="train", seed=100)
    ev_imgs, ev_lbls = get_cifar10_samples(cfg.data_root, num_samples=args.eval_n, split="test", seed=42)
    few_imgs, few_lbls = few_imgs.to(device), few_lbls.to(device)
    ev_imgs, ev_lbls = ev_imgs.to(device), ev_lbls.to(device)

    out = {"dataset": "cifar10", "arch": args.arch, "seed": args.seed,
           "eps_tr": args.eps_tr, "config": vars(args), "baseline": {}, "defended": {}}

    base = load_model(args.arch, cfg, device).eval()
    out["baseline"] = eval_axis(base, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                eps_list, args.steps, args.lr, args.batch, args.eval_bs)

    model = load_model(args.arch, cfg, device)
    train_loader, _ = get_cifar10_loaders(cfg.data_root, batch_size=args.batch_train,
                                          num_workers=args.num_workers)
    model.train()
    opt = optim.SGD(model.parameters(), lr=args.at_lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    ce = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x_adv = pgd_attack(model, x, y, args.eps_tr, args.pgd_steps, step)
            opt.zero_grad()
            loss = ce(model(x_adv), y)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        sched.step()
        print(f"  [pgdat eps={args.eps_tr:g}] epoch {ep+1}/{args.epochs} loss {tot/max(nb,1):.3f} ({time.time()-t0:.0f}s)", flush=True)

    out["defended"] = eval_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                eps_list, args.steps, args.lr, args.batch, args.eval_bs)

    print("\n eps | baseline FR | defended FR")
    for k in out["baseline"]:
        print("  %-4s |   %.3f     |   %.3f" % (k, out["baseline"][k]["fr_all"], out["defended"][k]["fr_all"]))

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fn = Path(args.out_dir) / f"pgdat_{args.arch}_epstr{args.eps_tr:g}_seed{args.seed}.json"
    json.dump(out, open(fn, "w"), indent=2)
    print("wrote", fn)


if __name__ == "__main__":
    main()
