#!/bin/bash
#SBATCH --job-name=scaleup_opt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-scaleup-opt-%A.out
#SBATCH --error=slurm-scaleup-opt-%A.err
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=6

# ============================================================================
# 一次提交跑完「预算解耦（scale-up）× 优化器」的 4 组新臂。
#
# 目的（对应审稿 M2「原语与优化器不可分离」）：
#   论文此前只有两个 scale-up 实例，而 TSC 恰好就是被比较的基线，于是
#   「原语效应」与「TSC 优化器效应」混在一列里。本 job 给另外 4 个优化器
#   各配一条 scale-up 臂（只在 ε_w=0.05 训 1 次 → 缩放到 0.1/0.2/0.3），
#   与【已归档】的同优化器逐预算重训臂相减，得到对角元
#       Δ(O, ε) = scale-up(O) − per-eps(O)
#   对角元里已经不含优化器差，只剩部署策略本身。
#
# 新增训练量：4 优化器 × 3 surrogate × 3 seed = 36 次训练（每次 1 run）
#   对照：既有 9 个 json 里，uap2017/ffa/ssa_energy/dmuap 各已按 ε 训过 3 次，
#   因此逐预算臂无需重跑 —— 这就是下面的 --skip_per_eps。
#
# 落盘：results_scaleup_opt/results_fewshot_sota_imagenet_{surrogate}_seed{seed}.json
#   （键名 reuse_uap2017 / reuse_ffa / reuse_ssa_energy / reuse_dmuap；
#    result["control"] 下是噪声对照）
# ============================================================================

cd $SLURM_SUBMIT_DIR
source ${HOME}/.bashrc 2>/dev/null || true
conda activate meta_uap

# ===== 预检 1：5 个评估模型权重缓存（计算节点离线，缺失则秒退）=====
python - <<'PY'
import sys, torchvision.models as M
need = {
    "resnet50": M.resnet50, "vgg16_bn": M.vgg16_bn, "resnet101": M.resnet101,
    "mobilenet_v2": M.mobilenet_v2, "vit_b_16": M.vit_b_16,
}
missing = []
for n, fn in need.items():
    try:
        fn(weights="IMAGENET1K_V1")
    except Exception:
        missing.append(n)
if missing:
    print("FATAL: 权重缓存缺失（计算节点离线）:", missing)
    print("请在登录节点预热：python -c \"import torchvision; "
          "[getattr(torchvision.models, n)(weights='IMAGENET1K_V1') for n in "
          "['resnet50','vgg16_bn','resnet101','mobilenet_v2','vit_b_16']]\"")
    sys.exit(1)
print("PREFLIGHT OK: 5 模型权重缓存齐全")
PY
if [ $? -ne 0 ]; then exit 1; fi

# ===== 预检 2：DM-UAP 官方 vendor 代码 =====
for f in sota_modern.py third_party/__init__.py \
         third_party/dmuap_vendor/attack_min_x_theta_adam.py \
         third_party/dmuap_vendor/PGDL2.py third_party/dmuap_vendor/utils_dm.py \
         third_party/dmuap_vendor/device.py; do
  if [ ! -f "$f" ]; then
    echo "FATAL: 缺文件 $f（DM-UAP 官方代码必须整套上传）"
    exit 1
  fi
done
echo "PREFLIGHT OK: DM-UAP vendor 文件齐全"

# ===== 预检 3：逐预算臂的归档结果必须在场，否则对角元算不出来 =====
NEED_ARCHIVE=0
for s in ${SURROGATES:-"resnet50 resnet101 vit_b_16"}; do
  for sd in 42 1342 2342; do
    f="results_fewshot_sota/results_fewshot_sota_imagenet_${s}_seed${sd}.json"
    [ -f "$f" ] || NEED_ARCHIVE=1
  done
done
if [ $NEED_ARCHIVE -eq 1 ]; then
  echo "WARN: results_fewshot_sota/ 里缺部分逐预算臂 json。"
  echo "      scale-up 臂仍会正常产出，但 Δ 对角元要等归档齐全后才能算。"
fi
echo "PREFLIGHT OK: 归档目录已检查"

# ===== 旋钮 =====
SURROGATES=${SURROGATES:-"resnet50 resnet101 vit_b_16"}
MODELS_ARG=${MODELS_ARG:-"resnet50,vgg16_bn,resnet101,mobilenet_v2,vit_b_16"}
OUT_DIR=${OUT_DIR:-results_scaleup_opt}
SEEDS=${SEEDS:-42,1342,2342}
STEPS=${STEPS:-200}
EVAL_N=${EVAL_N:-2000}
EVAL_BATCH=${EVAL_BATCH:-0}

# 要做 scale-up 的优化器清单。lws / tsc 已有归档，除非要复核否则不要加进来
# （加进来会重训并覆盖同名键，成本翻倍）。
SCALEUP=${SCALEUP:-"uap2017,ffa,ssa_energy,dmuap"}

# 噪声对照：把该优化器的逐预算臂在同 seed 下重跑一遍，用于估计
# 「新跑的 scale-up 臂 − 归档的逐预算臂」里混进多少 run-to-run 噪声。
# 留空可省掉这部分（约多 1/3 训练时间）。
CONTROL=${CONTROL:-uap2017}

DM_STEPS=${DM_STEPS:-60}
DM_THETA=${DM_THETA:-10}
DM_CC=${DM_CC:-10}
DM_BATCH=${DM_BATCH:-50}

EXTRA="--steps $STEPS --seeds $SEEDS --eval_n $EVAL_N --eval_batch $EVAL_BATCH
       --dm_steps $DM_STEPS --dm_theta_steps $DM_THETA --dm_cc $DM_CC --dm_batch $DM_BATCH
       --scaleup_opt $SCALEUP --skip_per_eps --skip_ceiling --reseed_per_method"
[ -n "$CONTROL" ] && EXTRA="$EXTRA --control_opt $CONTROL"

echo "=========================================================="
echo "JOB        = $SLURM_JOB_ID"
echo "SURROGATES = $SURROGATES"
echo "SCALEUP    = $SCALEUP"
echo "CONTROL    = ${CONTROL:-<none>}"
echo "OUT_DIR    = $OUT_DIR | SEEDS = $SEEDS | STEPS = $STEPS"
echo "EVAL_N     = $EVAL_N | EVAL_BATCH = $EVAL_BATCH（0=自动）"
echo "预计        = 每 surrogate 约 2h（36 次训练 + 60 次评估）"
echo "=========================================================="

mkdir -p "$OUT_DIR"
FAILED=""
t_all=$(date +%s)

for s in $SURROGATES; do
  echo ">>> surrogate=$s 开始 ($(date +%H:%M:%S))"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 python -u run_fewshot_sota.py \
    --dataset imagenet --surrogate $s --out_tag $s \
    --models "$MODELS_ARG" --out_dir "$OUT_DIR" $EXTRA \
    > log_scaleup_opt_$s.txt 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  if [ $rc -ne 0 ]; then
    echo "!! surrogate=$s 失败（退出码=$rc，耗时 ${dt}s）。log 末尾 40 行："
    tail -40 log_scaleup_opt_$s.txt
    FAILED="$FAILED $s"
  else
    echo "<<< 完成 surrogate=$s（耗时 ${dt}s）"
  fi
done

echo "----------------------------------------------------------"
echo "总耗时 $(( $(date +%s) - t_all ))s"
ls -l "$OUT_DIR"/results_fewshot_sota_imagenet_*_seed*.json 2>/dev/null | wc -l | \
  xargs -I{} echo "已落盘 json 数：{}（期望 $(( $(echo $SURROGATES | wc -w) * 3 ))）"

if [ -n "$FAILED" ]; then
  echo "!! PARTIAL FAILURE —— 失败的 surrogate:$FAILED"
  echo "!! $OUT_DIR 里只有成功的部分，切勿当作完整结果分析"
  exit 1
fi
echo "ALL DONE: $OUT_DIR"
echo "下一步（登录节点，秒级）：python analyze_scaleup_opt.py"
