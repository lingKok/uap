#!/bin/bash
#SBATCH --job-name=dirprop
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --output=log_dirprop_%x.out

# Budget-proportional lr schedule diagnostic:
#   reuse_lws | direct_lr0.05 (fixed) | direct_prop (lr = lr_w * eps / eps_w)
# All arms reseeded identically; 200 steps per budget.
cd $SLURM_SUBMIT_DIR
source ${HOME}/.bashrc 2>/dev/null || true
conda activate meta_uap

# ---- CUDA 环境自适应探测（与 slurm_p2_tuned.sh / slurm_warmft_tuned.sh 相同）----
export CUDA_DEVICE_ORDER=PCI_BUS_ID
probe_cuda() {
  for _ in 1 2 3; do
    python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null && return 0
    sleep 2
  done
  return 1
}
unset CUDA_VISIBLE_DEVICES
if probe_cuda; then
  echo "CUDA PROBE OK: unset CUDA_VISIBLE_DEVICES"
else
  GPU_UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$GPU_UUID" ] && CUDA_VISIBLE_DEVICES="$GPU_UUID" probe_cuda; then
    export CUDA_VISIBLE_DEVICES="$GPU_UUID"
    echo "CUDA PROBE OK: CUDA_VISIBLE_DEVICES=$GPU_UUID"
  elif CUDA_VISIBLE_DEVICES=0 probe_cuda; then
    export CUDA_VISIBLE_DEVICES=0
    echo "CUDA PROBE OK: CUDA_VISIBLE_DEVICES=0"
  elif CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-0}" probe_cuda; then
    export CUDA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-0}"
    echo "CUDA PROBE OK: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  else
    echo "FATAL: torch CUDA 不可用；NODE=$SLURM_NODELIST JOB=$SLURM_JOB_ID SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
    nvidia-smi --query-gpu=index,name,driver_version,memory.used,compute_mode --format=csv,noheader || true
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'count', torch.cuda.device_count())"
    echo "若该节点反复失败，请 sbatch --exclude=$SLURM_NODELIST 避开它"
    exit 1
  fi
fi

set -e
SURROGATES="${SURROGATES:-resnet50 vgg16_bn resnet101 mobilenet_v2 vit_b_16 convnext_tiny}"
SEEDS="${SEEDS:-42,1342,2342}"
EPS_TARGETS="${EPS_TARGETS:-0.1,0.2,0.3}"
LR_W="${LR_W:-0.01}"
FIXED_LR="${FIXED_LR:-0.05}"
EVAL_N="${EVAL_N:-2000}"
EVAL_BATCH="${EVAL_BATCH:-64}"
OUT_DIR="${OUT_DIR:-results_direct_prop}"
M5="resnet50,vgg16_bn,resnet101,mobilenet_v2,vit_b_16"
M6="resnet50,vgg16_bn,resnet101,mobilenet_v2,vit_b_16,convnext_tiny"

echo "JOB=$SLURM_JOB_ID | NODE=$SLURM_NODELIST | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "SURROGATES=$SURROGATES"
echo "SEEDS=$SEEDS | LR_W=$LR_W | FIXED_LR=$FIXED_LR | EPS_TARGETS=$EPS_TARGETS | OUT_DIR=$OUT_DIR"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'n', torch.cuda.device_count())"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
echo "NGPU=$NGPU"
[ "$NGPU" -ge 1 ] || { echo "FATAL: 可见 GPU 数为 0"; exit 1; }

for f in run_direct_prop.py fewshot_uap_method.py experiments.py; do
  [ -f "$f" ] || { echo "FATAL: 缺 $f（请在 meta_uap 根目录提交）"; exit 1; }
done

FAILED=""
for s in $SURROGATES; do
  case "$s" in
    convnext_tiny|vgg16_bn|mobilenet_v2) MODELS_ARG="$M6" ;;
    *) MODELS_ARG="$M5" ;;
  esac
  echo ">>> surrogate=$s models=$MODELS_ARG ($(date +%H:%M:%S))"
  if ! python -u run_direct_prop.py \
      --surrogate "$s" --models "$MODELS_ARG" \
      --seeds "$SEEDS" --eps_targets "$EPS_TARGETS" \
      --lr "$LR_W" --lr_w "$LR_W" --fixed_lr "$FIXED_LR" \
      --eval_n "$EVAL_N" --eval_batch "$EVAL_BATCH" \
      --out_dir "$OUT_DIR" > "log_dirprop_${s}.txt" 2>&1; then
    echo "!! surrogate=$s 失败，见 log_dirprop_${s}.txt"
    tail -20 "log_dirprop_${s}.txt"
    FAILED="$FAILED $s"
  else
    echo "<<< surrogate=$s 完成 ($(date +%H:%M:%S))"
  fi
done

echo "已落盘 json: $(ls "$OUT_DIR"/results_direct_prop_imagenet_*_seed*.json 2>/dev/null | wc -l)"
if [ -n "$FAILED" ]; then
  echo "!! PARTIAL FAILURE —$FAILED"
  exit 1
fi
echo "ALL DONE $(date +%H:%M:%S)"
