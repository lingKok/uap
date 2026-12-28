#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_fewshot_sota.py — 与已发表 UAP 方法同 few-shot 预算对比（堵「只是没用对方法」）。

方法（同一 few-shot 预算 K=200、同 ε 球、同步数 200，除 ceiling 外）：
  【T1 奠基层 2017–2018】
  direct       : uap_sgd(Adam, lr=0.01)，每 ε_t 单独训           ← 默认基线
  direct_lr0.05: uap_sgd(Adam, lr=0.05)，每 ε_t 单独训           ← 「只是没调 lr」对照
  uap2017      : Moosavi-Dezfooli CVPR'17 迭代聚合，每 ε_t 单独训
  ffa          : Mopuri BMVC'17 Fast Feature Fool，data-free
  ssa_energy   : Mopuri TPAMI'18 激活能量变体，data-free
  【T2 现代层 2024+】
  tsc          : TSC-UAP（TIFS 2024），每 ε_t 单独训纹理块
  dmuap        : DM-UAP（AAAI 2025，官方代码接入），动态 maximin，每 ε_t 单独训
                 ← 与本文"少样本"主张最直接竞争的方法（其论文用 500 样本）
  【OURS】
  reuse_lws    : ε_w=0.05 训 1 次 → 缩放到 {ε_t}（不重训）        ← 1 次训练
  reuse_tsc    : 本方法 × TSC（TIFS'24 组合），仍只训 1 次         ← 1 次训练
  ceiling      : many(2000) 图充分训（上界，非同预算）

注：早先计划的 "PG-UAP" 文献查无此方法，已替换为上述可核验基线（见
sota_uap_baselines.py 顶部说明）。

落盘：results_fewshot_sota/results_fewshot_sota_{dataset}_{surrogate}_seed{seed}.json
"""
import argparse
import json
import time
import random
import torch
import numpy as np
from pathlib import Path

from config import Config
from models import create_all_models, create_all_imagenet_models
from utils.data import get_cifar10_samples, get_imagenet_mini_samples
from experiments import uap_sgd, pd_ua
from utils.losses import clamp_uap
from fewshot_uap_method import eval_on_models, uap_sgd_warm
from sota_uap_baselines import uap2017_md, ffa, ssa, tsc_uap, tsc_patch, tsc_assemble
from sota_modern import dmuap


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_models(is_imagenet, names, device):
    models = (create_all_imagenet_models(names) if is_imagenet
              else create_all_models(names, Config().num_classes, Config().image_size))
    for n in names:
        models[n] = models[n].to(device).eval()
    return models


def get_data(is_imagenet, many, few_k, device, eval_n=2000, eval_batch=0):
    """eval_n / eval_batch 只影响【评估成本】，不影响训练；缩小它们仅用于冒烟测试。

    注意：FR 由模型预测与标签决定，与 eval batch 大小无关（模型处于 eval() 模式，
    BN 用 running stats），所以 eval_batch 可以放心调大提速。
    """
    if is_imagenet:
        many_imgs, many_lbls = get_imagenet_mini_samples(num_samples=many, split="train", image_size=224, seed=100)
        eval_imgs, eval_lbls = get_imagenet_mini_samples(num_samples=eval_n, split="val", image_size=224, seed=42)
        eb = eval_batch if eval_batch > 0 else 16
    else:
        many_imgs, many_lbls = get_cifar10_samples(Config().data_root, num_samples=many, split="train", seed=100)
        eval_imgs, eval_lbls = get_cifar10_samples(Config().data_root, num_samples=eval_n, split="test", seed=42)
        eb = eval_batch if eval_batch > 0 else 128
    few_imgs, few_lbls = many_imgs[:few_k], many_lbls[:few_k]
    return (many_imgs.to(device), many_lbls.to(device),
            few_imgs.to(device), few_lbls.to(device),
            eval_imgs.to(device), eval_lbls.to(device), eb)


def build_trainers(a, model, few_imgs, few_lbls, shape, device):
    """优化器名 → 「在给定 ε 上训练一次」的函数。

    scale-up 臂与逐预算重训臂共用这一张表，因此两者的唯一差别是**训几次**，
    而不是换了个实现。这样 --scaleup_opt 才能把「原语」与「优化器」分开：
    对角元 scale-up(O) − per-eps(O) 里只剩下部署策略这一项。

    说明：`lws` 与 `direct` 是同一个 uap_sgd，名字分开只为与论文术语对应；
    `tsc` 返回的是小纹理块 v（不是整幅 δ），由 scale_from_w 负责缩放+平铺。
    """
    t = {
        "lws": lambda eps: uap_sgd(model, few_imgs, few_lbls, eps, steps=a.steps, lr=a.lr),
        "direct": lambda eps: uap_sgd(model, few_imgs, few_lbls, eps, steps=a.steps, lr=a.lr),
        "direct_lr0.05": lambda eps: uap_sgd(model, few_imgs, few_lbls, eps,
                                             steps=a.steps, lr=0.05),
        "lws_lr05": lambda eps: uap_sgd(model, few_imgs, few_lbls, eps,
                                        steps=a.steps, lr=0.05),
        "uap2017": lambda eps: uap2017_md(model, few_imgs, few_lbls, eps, steps=a.steps,
                                          lr=a.lr_uap2017, batch_size=a.batch_size),
        "ffa": lambda eps: ffa(model, shape, eps, steps=a.steps, lr=a.lr_df,
                               n_layers=a.df_layers, batch=a.batch_df, device=device),
        "ssa_energy": lambda eps: ssa(model, shape, eps, steps=a.steps, lr=a.lr_df,
                                      n_layers=a.df_layers, batch=a.batch_df, device=device),
        "tsc": lambda eps: tsc_patch(model, few_imgs, few_lbls, eps, alpha=a.tsc_alpha,
                                     steps=a.steps, lr=a.lr),
        # 第 7 个优化器（out-of-sample 检验用）：Moosavi-Dezfooli 投影梯度+动量
        "pd_ua": lambda eps: pd_ua(model, few_imgs, few_lbls, eps, steps=a.steps,
                                   lr=a.lr, momentum=0.9, batch_size=a.batch_size),
    }
    if not a.skip_modern:
        t["dmuap"] = lambda eps: dmuap(
            model, few_imgs, eps, steps=a.dm_steps, batch_size=a.dm_batch,
            beta=a.dm_beta, step_decay=a.dm_step_decay, rho=a.dm_rho, aa=a.dm_aa,
            cc=a.dm_cc, theta_steps=a.dm_theta_steps, smooth_rate=a.dm_smooth,
            momentum=a.dm_momentum, cross_loss=a.dm_cross_loss)
    return t


def per_eps_call(name, eps, a, trainers):
    """逐预算臂的调用：TSC 必须把纹理块平铺成整幅，其余优化器直接返回整幅 δ。

    `trainers["tsc"]` 返回的是 (C, H/α, W/α) 的小纹理块——scale-up 需要的是它
    （先缩放再平铺，见 scale_from_w），但逐预算评估需要整幅张量。这一层把两种
    需求分开，等价于旧版直接调 tsc_uap()。
    """
    delta = trainers[name](eps)
    if name == "tsc":
        return tsc_assemble(delta, eps, a.tsc_alpha)
    return delta


def meta_stem(name):
    """meta 键前缀：lws 沿用旧键名 reuse_*（既有分析与表格按名读取），其余加后缀。"""
    return "reuse" if name == "lws" else f"reuse_{name}"


def scale_from_w(name, delta_w, tgt, a):
    """把 ε_w 上训好的解放大到目标预算（原语本体：一次乘法 + 一次投影）。

    TSC 的 ε_w 解是小纹理块，必须先缩放再平铺，因此走 tsc_assemble；
    其余优化器返回整幅 δ，直接线性放大后投影回 ε 球。
    """
    if name == "tsc":
        return tsc_assemble(delta_w, tgt, a.tsc_alpha, eps_in=a.eps_w)
    return clamp_uap(delta_w * (tgt / a.eps_w), tgt)


def run_seed(a, surrogate, seed, device, all_names):
    set_seed(seed)
    models = load_models(a.dataset == "imagenet", all_names, device)
    many_imgs, many_lbls, few_imgs, few_lbls, eval_imgs, eval_lbls, eb = get_data(
        a.dataset == "imagenet", a.many, a.few_k, device,
        eval_n=a.eval_n, eval_batch=a.eval_batch)
    model = models[surrogate]
    targets = [float(e) for e in a.eps_targets.split(",") if e.strip()]
    shape = tuple(few_imgs[0].shape)

    result = {"surrogate": surrogate, "seed": seed, "config": vars(a),
              "methods": {}, "ceiling": {}, "meta": {}, "errors": {}}

    # ---- 1) 预算解耦（scale-up）臂：每个优化器只在 ε_w 训 1 次，再线性放大 ----
    # 与旧版的唯一语义差别：臂的清单来自 --scaleup_opt 而不是硬编码两格。
    # 默认值 "lws,tsc" 复现旧版逐字节相同的两格（reuse_lws / reuse_tsc）。
    trainers = build_trainers(a, model, few_imgs, few_lbls, shape, device)
    scale_names = [s.strip() for s in a.scaleup_opt.split(",") if s.strip()]
    delta_w_lws = None
    for name in scale_names:
        if name not in trainers:
            raise SystemExit(f"--scaleup_opt 含未知优化器 {name!r}；可用：{sorted(trainers)}")
        if a.reseed_per_method:
            set_seed(seed)
        key = f"reuse_{name}"
        stem = meta_stem(name)
        t0 = time.time()
        try:
            delta_w = trainers[name](a.eps_w)
        except Exception as exc:                      # 单臂失败不再毁掉整个 seed
            result["errors"][key] = f"{type(exc).__name__}: {exc}"
            print(f"!! [{surrogate}] seed{seed} {key} 训练失败，跳过：{exc}", flush=True)
            continue
        result["meta"][f"{stem}_train_time_w"] = time.time() - t0
        result["meta"][f"{stem}_n_train_runs"] = 1
        if name == "lws":
            delta_w_lws = delta_w
        result["methods"][key] = {}
        for tgt in targets:
            try:
                uap_t = scale_from_w(name, delta_w, tgt, a)
                print(f"  [{surrogate}] seed{seed} {key} ε={tgt:.2f} 评估中 ...", flush=True)
                result["methods"][key][str(tgt)] = eval_on_models(
                    uap_t, tgt, models, eval_imgs, eval_lbls, eb)
                print(f"  [{surrogate}] seed{seed} {key} ε={tgt:.2f} "
                      f"白盒FR={result['methods'][key][str(tgt)][surrogate]['fr_all']:.3f} "
                      f"sat={result['methods'][key][str(tgt)][surrogate]['sat_frac']:.3f}", flush=True)
            except Exception as exc:
                result["errors"][f"{key}@{tgt}"] = f"{type(exc).__name__}: {exc}"
                print(f"!! [{surrogate}] seed{seed} {key} ε={tgt:.2f} 评估失败：{exc}", flush=True)

    # ---- 1b) warm-start-then-finetune 臂（R1 要求的缺失对照）----
    # 从同一 seed 的 ε_w 解出发，缩放到目标 ε 后以同一优化器在 ε 上继续投影上升
    # warmft_steps 步。与 reuse_lws 只差这一步续训，因此 Δ(warmft − direct) 就是
    # 「热启动 + 少量微调」相对逐预算重训的效应。当前只对 SGD 对角元 (lws) 实现。
    if a.warmft_steps > 0 and "lws" in scale_names:
        key = "warmft_lws"
        if a.reseed_per_method:
            set_seed(seed)
        # 与 reuse_lws 共享同一个 ε_w 解（同 seed、同一次训练），只加续训这一步。
        if delta_w_lws is None:
            delta_w = trainers["lws"](a.eps_w)
        else:
            delta_w = delta_w_lws
        result["methods"][key] = {}
        result["meta"][f"{key}_train_time_w"] = 0.0
        result["meta"][f"{key}_n_train_runs"] = 1
        for tgt in targets:
            try:
                uap_t = scale_from_w("lws", delta_w, tgt, a)
                t0 = time.time()
                uap_t = uap_sgd_warm(model, few_imgs, few_lbls, tgt, uap_t,
                                     steps=a.warmft_steps, lr=a.lr)
                print(f"  [{surrogate}] seed{seed} {key} ε={tgt:.2f} 热启动续训 {a.warmft_steps} 步 "
                      f"({time.time()-t0:.0f}s)，评估中 ...", flush=True)
                result["methods"][key][str(tgt)] = eval_on_models(
                    uap_t, tgt, models, eval_imgs, eval_lbls, eb)
                print(f"  [{surrogate}] seed{seed} {key} ε={tgt:.2f} "
                      f"白盒FR={result['methods'][key][str(tgt)][surrogate]['fr_all']:.3f}",
                      flush=True)
            except Exception as exc:
                result["errors"][f"{key}@{tgt}"] = f"{type(exc).__name__}: {exc}"
                print(f"!! [{surrogate}] seed{seed} {key} ε={tgt:.2f} 失败：{exc}", flush=True)

    # ---- 2) 需要按 ε 重训的基线 ----
    if not a.skip_per_eps:
        if getattr(a, "per_eps_only", ""):
            per_eps_names = [s.strip() for s in a.per_eps_only.split(",") if s.strip()]
        else:
            per_eps_names = ["direct", "direct_lr0.05", "uap2017", "ffa", "ssa_energy", "tsc"]
            if not a.skip_modern:
                per_eps_names.append("dmuap")
        for m_name in per_eps_names:
            if a.reseed_per_method:
                set_seed(seed)
            result["methods"][m_name] = {}
            t_total = 0.0
            for tgt in targets:
                t0 = time.time()
                try:
                    uap = per_eps_call(m_name, tgt, a, trainers)
                except Exception as exc:              # 单臂失败不再毁掉整个 seed
                    result["errors"][f"{m_name}@{tgt}"] = f"train {type(exc).__name__}: {exc}"
                    print(f"!! [{surrogate}] seed{seed} {m_name} ε={tgt:.2f} "
                          f"训练失败，跳过：{exc}", flush=True)
                    continue
                t_total += time.time() - t0
                print(f"  [{surrogate}] seed{seed} {m_name} ε={tgt:.2f} 训练完成({t_total:.0f}s)，"
                      f"评估 {len(models)} 模型 × {len(eval_imgs)} 图 ...", flush=True)
                try:
                    result["methods"][m_name][str(tgt)] = eval_on_models(
                        uap, tgt, models, eval_imgs, eval_lbls, eb)
                    print(f"  [{surrogate}] seed{seed} {m_name} ε={tgt:.2f} "
                          f"白盒FR={result['methods'][m_name][str(tgt)][surrogate]['fr_all']:.3f}",
                          flush=True)
                except Exception as exc:
                    result["errors"][f"{m_name}@{tgt}"] = f"eval {type(exc).__name__}: {exc}"
                    print(f"!! [{surrogate}] seed{seed} {m_name} ε={tgt:.2f} "
                          f"评估失败：{exc}", flush=True)
            result["meta"][f"{m_name}_train_time_total"] = t_total
            result["meta"][f"{m_name}_n_train_runs"] = len(targets)

    # ---- 2b) 同进程噪声对照 ----
    # Δ 对角元是「新跑的 scale-up 臂 − 归档的逐预算臂」，两者 RNG 位置不同。
    # 这里把指定优化器的逐预算臂在同 seed 下重跑一遍存在 control 下，
    # 用来把 run-to-run 噪声从 Δ 里估出来（判据仍是 1.2pp 跨任务地板）。
    if a.control_opt:
        result["control"] = {}
        for name in [s.strip() for s in a.control_opt.split(",") if s.strip()]:
            if name not in trainers:
                raise SystemExit(f"--control_opt 含未知优化器 {name!r}")
            if a.reseed_per_method:
                set_seed(seed)
            result["control"][name] = {}
            for tgt in targets:
                uap = per_eps_call(name, tgt, a, trainers)
                result["control"][name][str(tgt)] = eval_on_models(
                    uap, tgt, models, eval_imgs, eval_lbls, eb)
                print(f"  [{surrogate}] seed{seed} control:{name} ε={tgt:.2f} "
                      f"白盒FR={result['control'][name][str(tgt)][surrogate]['fr_all']:.3f}",
                      flush=True)

    # ---- 3) ceiling ----
    if not a.skip_ceiling:
        for tgt in targets:
            try:
                uap_c = uap_sgd(model, many_imgs, many_lbls, tgt, steps=a.steps_ceiling, lr=a.lr)
                result["ceiling"][str(tgt)] = eval_on_models(
                    uap_c, tgt, models, eval_imgs, eval_lbls, eb)
                print(f"  [{surrogate}] seed{seed} ceiling ε={tgt:.2f} "
                      f"白盒FR={result['ceiling'][str(tgt)][surrogate]['fr_all']:.3f}", flush=True)
            except Exception as exc:
                result["errors"][f"ceiling@{tgt}"] = f"{type(exc).__name__}: {exc}"
                print(f"!! [{surrogate}] seed{seed} ceiling ε={tgt:.2f} 失败：{exc}", flush=True)

    if result["errors"]:
        print(f"!! [{surrogate}] seed{seed} 有 {len(result['errors'])} 处失败，"
              f"已写入 json 的 errors 字段：{sorted(result['errors'])}", flush=True)
    model.cpu(); torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="imagenet")
    p.add_argument("--surrogate", required=True)
    p.add_argument("--models", default="auto")
    p.add_argument("--eps_targets", default="0.1,0.2,0.3")
    p.add_argument("--eps_w", type=float, default=0.05)
    p.add_argument("--few_k", type=int, default=200)
    p.add_argument("--many", type=int, default=2000)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--steps_ceiling", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.01, help="direct/reuse 的 Adam lr")
    p.add_argument("--lr_uap2017", type=float, default=0.02, help="CVPR'17 累积步长")
    p.add_argument("--lr_df", type=float, default=0.02, help="data-free(ffa/ssa) Adam lr")
    p.add_argument("--df_layers", type=int, default=5, help="data-free 激活探针层数")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--batch_df", type=int, default=16, help="data-free 随机输入 batch")
    p.add_argument("--tsc_alpha", type=int, default=4,
                   help="TSC-UAP 纹理分割比 α（须整除 224；α=4 → 56×56 纹理块）")
    # ---- DM-UAP (AAAI 2025) 官方超参，见官方 run.sh ----
    p.add_argument("--skip_modern", action="store_true", help="跳过 DM-UAP（只跑 T1/T2/ours）")
    p.add_argument("--dm_steps", type=int, default=60,
                   help="DM-UAP 外层更新次数（默认 60≈1260 次图像回传，算力上偏向基线）")
    p.add_argument("--dm_batch", type=int, default=50, help="DM-UAP batch（官方 125）")
    p.add_argument("--dm_beta", type=float, default=9.0, help="clamped-CE 上界 β（官方 9）")
    p.add_argument("--dm_step_decay", type=float, default=0.1, help="官方 step_decay=0.1")
    p.add_argument("--dm_rho", type=float, default=4.0, help="权重扰动半径 ρ（官方 4）")
    p.add_argument("--dm_aa", type=float, default=25.0, help="x 对抗课程上界 aa（官方 25）")
    p.add_argument("--dm_cc", type=int, default=10, help="x 步数 cc（官方 10）")
    p.add_argument("--dm_theta_steps", type=int, default=10, help="权重扰动步数（官方 10）")
    p.add_argument("--dm_smooth", type=float, default=0.2, help="label smoothing（官方 0.2）")
    p.add_argument("--dm_momentum", type=int, default=0, help="官方 Momentum=0")
    p.add_argument("--dm_cross_loss", type=int, default=1, help="官方 cross_loss=1")
    p.add_argument("--seeds", default="42,1342,2342")
    # ---- 预算解耦（scale-up）× 优化器 的实验开关 ----
    p.add_argument("--scaleup_opt", default="lws,tsc",
                   help="哪些优化器做 scale-up（只在 ε_w 训 1 次再缩放）。可选："
                        "lws,tsc,uap2017,ffa,ssa_energy,dmuap。默认复现既有两格。")
    p.add_argument("--skip_per_eps", action="store_true",
                   help="跳过逐预算重训基线（逐预算臂已归档时用，省 3× 训练与评估）")
    p.add_argument("--skip_ceiling", action="store_true", help="跳过 2000-shot 天花板")
    p.add_argument("--per_eps_only", default="",
                   help="只跑这些逐预算臂（逗号分隔）。留空=默认六个/七个全跑。"
                        "加新优化器时配合 --skip_per_eps 之外的用法：只想要 pd_ua 就传 pd_ua")
    p.add_argument("--control_opt", default="",
                   help="把这些优化器的逐预算重训在同 seed 下重跑一遍，存 result['control']，"
                        "用于估计「新臂 − 归档臂」里混入的 run-to-run 噪声")
    p.add_argument("--warmft_steps", type=int, default=0,
                   help=">0 时额外跑 warm-start-finetune 臂：ε_w 解缩放到目标 ε 后"
                        "用同一优化器续训这么多步（只对 lws 实现）")
    p.add_argument("--reseed_per_method", action="store_true",
                   help="每个方法训练前重置 RNG。只跑臂子集时必须开，否则会继承被跳过方法的 RNG 状态")
    p.add_argument("--eval_n", type=int, default=2000,
                   help="评估集大小（评估是主要耗时来源；冒烟可设 64，正式实验保持 2000）")
    p.add_argument("--eval_batch", type=int, default=0,
                   help="评估 batch；0=自动(imagenet 16 / cifar 128)。调大只提速不改结果")
    p.add_argument("--out_dir", default="results_fewshot_sota")
    p.add_argument("--out_tag", default="")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_img = args.dataset == "imagenet"
    if args.models == "auto":
        names = (["resnet50", "vgg16_bn", "resnet101", "mobilenet_v2", "vit_b_16"]
                 if is_img else Config().meta_train_models + Config().meta_test_models)
    else:
        names = [m.strip() for m in args.models.split(",") if m.strip()]

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.out_tag or args.surrogate

    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        res = run_seed(args, args.surrogate, seed, device, names)
        with open(out_dir / f"results_fewshot_sota_{args.dataset}_{tag}_seed{seed}.json", "w") as f:
            json.dump(res, f, indent=2)
        print(f"[保存] {out_dir}/results_fewshot_sota_{args.dataset}_{tag}_seed{seed}.json", flush=True)


if __name__ == "__main__":
    main()
