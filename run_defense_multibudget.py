#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_defense_multibudget.py -- C1-v2: a multi-budget UAP-AT defence from ONE run?

Two ways to build the adversarial-training bank over the budget axis EPS_LIST:
  bank=scaleup   : K training runs at eps_w, each rescaled to every eps
  bank=perbudget : one training run per eps (K repeats each)
Both banks have K*len(EPS_LIST) perturbations.  Train UAP-AT identically with
the bank; evaluate along the axis with the per-eps attacker.

If the scaleup bank defends the axis as well as the perbudget bank, then the
budget axis is affordable at 1/B of the attack cost (the paper's primitive,
moved to the defence side).

Output: results_defense_mb/mb_{bank}_{arch}_seed{seed}.json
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
    model = create_model(arch, cfg.num_classes, cfg.image_size)
    ck = Path(cfg.save_dir) / f"{arch}.pt"
    if not ck.exists():
        raise FileNotFoundError(f"missing CIFAR checkpoint: {ck}")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False))
    return model.to(device)


def eval_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
              eps_list, steps, lr, batch, eval_bs):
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
    model.eval()
    u_w = uap_sgd(model, few_imgs, few_lbls, eps_w, steps=steps, lr=lr, batch_size=batch)
    out = {}
    for eps in eps_list:
        u = clamp_uap(u_w * (eps / eps_w), eps)
        m = compute_metrics(model, u, ev_imgs, ev_lbls, batch_size=eval_bs)
        m["sat"] = float((u.abs() >= eps - 1e-4).float().mean().item())
        out[f"{eps:g}"] = m
    return out


def build_scaleup_bank(model, few_imgs, few_lbls, eps_list, eps_w, k, steps, lr, batch):
    """K runs at eps_w, each rescaled to every eps -> K*len(eps_list) rows."""
    model.eval()
    rows = []
    for _ in range(k):
        dw = uap_sgd(model, few_imgs, few_lbls, eps_w, steps=steps, lr=lr, batch_size=batch).detach()
        for eps in eps_list:
            rows.append(clamp_uap(dw * (eps / eps_w), eps))
    return torch.stack(rows)


def build_perbudget_bank(model, few_imgs, few_lbls, eps_list, k, steps, lr, batch):
    """K runs at every eps -> K*len(eps_list) rows."""
    model.eval()
    rows = []
    for eps in eps_list:
        for _ in range(k):
            rows.append(uap_sgd(model, few_imgs, few_lbls, eps,
                                steps=steps, lr=lr, batch_size=batch).detach())
    return torch.stack(rows)


def uap_at(model, train_loader, bank, epochs, at_lr, device, tag=""):
    """universal adversarial training with a fixed multi-budget bank."""
    model.train()
    opt = optim.SGD(model.parameters(), lr=at_lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ce = nn.CrossEntropyLoss()
    bank = bank.to(device)
    K = bank.shape[0]
    for ep in range(epochs):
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
        print(f"  [{tag}] epoch {ep+1}/{epochs} loss {tot/max(nb,1):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--bank", choices=["scaleup", "perbudget"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eps_list", default="0.05,0.1,0.2,0.3")
    ap.add_argument("--eps_w", type=float, default=0.05)
    ap.add_argument("--bank_k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--at_lr", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--batch_train", type=int, default=256)
    ap.add_argument("--few_k", type=int, default=200)
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--eval_bs", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", default="results_defense_mb")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1; args.eval_n = 256; args.steps = 20

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    eps_list = [float(x) for x in args.eps_list.split(",") if x.strip()]

    few_imgs, few_lbls = get_cifar10_samples(cfg.data_root, num_samples=args.few_k, split="train", seed=100)
    ev_imgs, ev_lbls = get_cifar10_samples(cfg.data_root, num_samples=args.eval_n, split="test", seed=42)
    few_imgs, few_lbls = few_imgs.to(device), few_lbls.to(device)
    ev_imgs, ev_lbls = ev_imgs.to(device), ev_lbls.to(device)

    out = {"dataset": "cifar10", "arch": args.arch, "seed": args.seed, "bank": args.bank,
           "config": vars(args), "baseline": {}, "defended": {},
           "baseline_scaleup": {}, "defended_scaleup": {}}

    base = load_model(args.arch, cfg, device).eval()
    out["baseline"] = eval_axis(base, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                eps_list, args.steps, args.lr, args.batch, args.eval_bs)
    out["baseline_scaleup"] = eval_scaleup_axis(base, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                                eps_list, args.eps_w, args.steps, args.lr,
                                                args.batch, args.eval_bs)
    print("[baseline] done", flush=True)

    model = load_model(args.arch, cfg, device)
    t0 = time.time()
    if args.bank == "scaleup":
        bank = build_scaleup_bank(model, few_imgs, few_lbls, eps_list, args.eps_w,
                                  args.bank_k, args.steps, args.lr, args.batch)
    else:
        bank = build_perbudget_bank(model, few_imgs, few_lbls, eps_list,
                                    args.bank_k, args.steps, args.lr, args.batch)
    print(f"[bank={args.bank}] built shape {tuple(bank.shape)} ({time.time()-t0:.0f}s)", flush=True)

    train_loader, _ = get_cifar10_loaders(cfg.data_root, batch_size=args.batch_train,
                                          num_workers=args.num_workers)
    t0 = time.time()
    model = uap_at(model, train_loader, bank, args.epochs, args.at_lr, device,
                   tag=f"{args.bank}@{args.arch}")
    print(f"[AT bank={args.bank}] done ({time.time()-t0:.0f}s)", flush=True)

    out["defended"] = eval_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                eps_list, args.steps, args.lr, args.batch, args.eval_bs)
    out["defended_scaleup"] = eval_scaleup_axis(model, few_imgs, few_lbls, ev_imgs, ev_lbls,
                                                eps_list, args.eps_w, args.steps, args.lr,
                                                args.batch, args.eval_bs)

    print("\n eps | baseline FR | defended FR")
    for k in out["baseline"]:
        print("  %-4s |   %.3f     |   %.3f" % (k, out["baseline"][k]["fr_all"], out["defended"][k]["fr_all"]))

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fn = Path(args.out_dir) / f"mb_{args.bank}_{args.arch}_seed{args.seed}.json"
    json.dump(out, open(fn, "w"), indent=2)
    print("wrote", fn)


if __name__ == "__main__":
    main()
