#!/bin/bash
#SBATCH --job-name=surr6
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-surr6-%A.out
#SBATCH --error=slurm-surr6-%A.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=6

# ============================================================================
# 把推断单位从 3 个 surrogate 扩到 6。
#
# 为什么这是唯一还值钱的补实验：
#   全篇所有配对结论的独立单位是 surrogate，不是 seed。n=3 时精确符号翻转
#   检验的 p 下限是 2/2^3 = 0.25，所以任何一格（哪怕 +27.2pp）都只能描述性
#   报告。n=6 时下限降到 2/2^6 = 0.031，同一批数字就从"观察"变成"可检验"。
#   这是唯一一处能用算力直接换掉一个 P0 的地方。
#
# 设计约束（很重要）：迁移池固定为论文现有的 5 个模型，不再扩容。
#   若把 convnext_tiny 也加进池子，11 张表全部要重算，逐字节复现作废。
#   因此：
#     - vgg16_bn / mobilenet_v2 作 surrogate 时，用标准 5 模型池（黑盒均值
#       取其余 4 个），与既有 3 个 surrogate 完全同口径；
#     - convnext_tiny 只作 surrogate、不作 target，其黑盒均值取全部 5 个
#       target。这一处不对称须在表 caption 里写明（4 vs 5 个 target）。
#
# 每个新 surrogate 跑完整的 7 行对角元（scale-up + 逐预算重训），因此新老
# 数据可以并到同一张 tab:diagonal：老 3 个 surrogate 来自
# results_fewshot_sota/ + results_scaleup_opt/，新 3 个来自本 job 的
# results_surr6/。三个目录的 surrogate 互不重叠，求均值时直接并集即可。
#
# 落盘：results_surr6/results_fewshot_sota_imagenet_{surrogate}_seed{seed}.json
# 预计：约 4h/surrogate（27 次训练 + 39 次评估/seed），3 个约 12-14h。
# ============================================================================

cd $SLURM_SUBMIT_DIR
source ${HOME}/.bashrc 2>/dev/null || true
conda activate meta_uap

# ===== 预检 1：6 个模型的权重缓存（计算节点离线，缺失则秒退）=====
python - <<'PY'
import sys, torchvision.models as M
need = ["resnet50", "vgg16_bn", "resnet101", "mobilenet_v2", "vit_b_16",
        "convnext_tiny"]
missing = []
for n in need:
    try:
        getattr(M, n)(weights="IMAGENET1K_V1")
    except Exception:
        missing.append(n)
if missing:
    print("FATAL: 权重缓存缺失（计算节点离线）:", missing)
    print("请在登录节点预热：python -c \"import torchvision.models as M; "
          "[getattr(M,n)(weights='IMAGENET1K_V1') for n in "
          "['resnet50','vgg16_bn','resnet101','mobilenet_v2','vit_b_16','convnext_tiny']]\"")
    sys.exit(1)
print("PREFLIGHT OK: 6 模型权重缓存齐全")
PY
if [ $? -ne 0 ]; then exit 1; fi

# ===== 预检 2：DM-UAP vendor =====
for f in sota_modern.py third_party/__init__.py \
         third_party/dmuap_vendor/attack_min_x_theta_adam.py \
         third_party/dmuap_vendor/PGDL2.py third_party/dmuap_vendor/utils_dm.py \
         third_party/dmuap_vendor/device.py; do
  if [ ! -f "$f" ]; then echo "FATAL: 缺文件 $f"; exit 1; fi
done
echo "PREFLIGHT OK: DM-UAP vendor 文件齐全"

# ===== 旋钮 =====
# 顺序按单次成本从低到高：万一超时，先保住能用 5 个 surrogate 的部分结果。
SURROGATES=${SURROGATES:-"mobilenet_v2 vgg16_bn convnext_tiny"}
OBJ5=${OBJ5:-"resnet50,vgg16_bn,resnet101,mobilenet_v2,vit_b_16"}
OBJ6=${OBJ6:-"resnet50,vgg16_bn,resnet101,mobilenet_v2,vit_b_16,convnext_tiny"}
OUT_DIR=${OUT_DIR:-results_surr6}
SEEDS=${SEEDS:-42,1342,2342}
STEPS=${STEPS:-200}
EVAL_N=${EVAL_N:-2000}
EVAL_BATCH=${EVAL_BATCH:-0}

# 7 行对角元：6 个 scale-up 臂（lws = Adam lr0.01 的 SGD 家族）+ 全部逐预算臂
SCALEUP=${SCALEUP:-"lws,tsc,uap2017,ffa,ssa_energy,dmuap"}

DM_STEPS=${DM_STEPS:-60}
DM_THETA=${DM_THETA:-10}
DM_CC=${DM_CC:-10}
DM_BATCH=${DM_BATCH:-50}

echo "=========================================================="
echo "JOB        = $SLURM_JOB_ID"
echo "SURROGATES = $SURROGATES  （既有 resnet50/resnet101/vit_b_16 不重跑）"
echo "SCALEUP    = $SCALEUP"
echo "OUT_DIR    = $OUT_DIR | SEEDS = $SEEDS | STEPS = $STEPS"
echo "EVAL_N     = $EVAL_N | EVAL_BATCH = $EVAL_BATCH（0=自动）"
echo "预计        = 约 4h/surrogate，总计 12-14h"
echo "=========================================================="

mkdir -p "$OUT_DIR"

# ===== 互斥锁：防止重复提交的两个作业同时写同一批 json =====
# sbatch 超时【不等于】未提交——控制器可能在 30s 之后才收下作业。
# 两个实例并发写 results_surr6/ 下同名文件会互相覆盖，得到半新半旧的结果。
# 用 mkdir 的原子性做锁；被 kill -9 留下的陈旧锁可用 FORCE=1 绕过。
LOCK="$OUT_DIR/.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "未知")
  if [ "${FORCE:-0}" = "1" ]; then
    echo "WARN: 锁被 $OWNER 持有，FORCE=1 → 强行接管（仅当确认对方已死后使用）"
    rm -rf "$LOCK"; mkdir "$LOCK" 2>/dev/null
  else
    echo "FATAL: $LOCK 已被占用（持有者：$OWNER）。"
    echo "       另一个作业可能正在写 $OUT_DIR。先跑 squeue -u \$USER 确认；"
    echo "       若确认对方已不在运行，用 FORCE=1 sbatch slurm_surrogate6.sh 接管。"
    exit 1
  fi
fi
echo "job $SLURM_JOB_ID host $(hostname) start $(date +%F_%T)" > "$LOCK/owner"
trap 'rm -rf "$LOCK"' EXIT
echo "PREFLIGHT OK: 已取得 $OUT_DIR 写锁"

FAILED=""
t_all=$(date +%s)

for s in $SURROGATES; do
  # convnext_tiny 只作 surrogate，故用 6 模型列表（它自己也在里面，评估时自动排除自己）；
  # 另外两个沿用标准 5 模型池，保证与既有 surrogate 同口径。
  case "$s" in
    convnext_tiny|swin_t|efficientnet_b0) MODELS="$OBJ6" ;;
    *)                                     MODELS="$OBJ5" ;;
  esac
  echo ">>> surrogate=$s 开始 ($(date +%H:%M:%S))  models=$MODELS"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 python -u run_fewshot_sota.py \
    --dataset imagenet --surrogate "$s" --out_tag "$s" \
    --models "$MODELS" --out_dir "$OUT_DIR" \
    --steps $STEPS --seeds $SEEDS --eval_n $EVAL_N --eval_batch $EVAL_BATCH \
    --dm_steps $DM_STEPS --dm_theta_steps $DM_THETA --dm_cc $DM_CC --dm_batch $DM_BATCH \
    --scaleup_opt $SCALEUP --skip_ceiling --reseed_per_method \
    > log_surr6_$s.txt 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  if [ $rc -ne 0 ]; then
    echo "!! surrogate=$s 失败（退出码=$rc，耗时 ${dt}s）。log 末尾 40 行："
    tail -40 log_surr6_$s.txt
    FAILED="$FAILED $s"
  else
    echo "<<< 完成 surrogate=$s（耗时 ${dt}s）"
  fi
done

echo "----------------------------------------------------------"
echo "总耗时 $(( $(date +%s) - t_all ))s"
N=$(ls "$OUT_DIR"/results_fewshot_sota_imagenet_*_seed*.json 2>/dev/null | wc -l)
echo "已落盘 json 数：$N（期望 $(( $(echo $SURROGATES | wc -w) * 3 ))）"

if [ -n "$FAILED" ]; then
  echo "!! PARTIAL FAILURE —— 失败的 surrogate:$FAILED"
  echo "!! 缺 1 个 surrogate 时 n=5（p 下限 0.0625），缺 2 个就退回 n=4，务必看这行"
  exit 1
fi
echo "ALL DONE: $OUT_DIR"
echo "下一步（登录节点，秒级）：python make_tables.py  # 重生成 tab:diagonal"
