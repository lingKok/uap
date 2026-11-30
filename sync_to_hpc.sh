#!/bin/bash
# ================================================================
# sync_to_hpc.sh
# 把本地 meta_uap 代码同步到超算（不含数据 / checkpoints / 日志）
#
# 用法（在 Git Bash 里运行，不要进 SSH 会话里跑）:
#   bash sync_to_hpc.sh
#
# 第一次使用：把下面 CLUSTER_HOST 改成你 ssh 登录用的地址，例如
#   CLUSTER_HOST="<USER>@<CLUSTER-HOST>"
# 或 IP 形式:  CLUSTER_HOST="<USER>@<CLUSTER-IP>"
# （就是你在自己电脑上敲 ssh 时 @ 前面的那一串 + @ + 主机地址）
# ================================================================
CLUSTER_HOST="<USER>@<CLUSTER-HOST>"

LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_DIR="~/meta_uap"

# 排除：缓存 / 本地权重 / 本地日志 / 本地结果 / paper 写作目录
EXCLUDES=(
  --exclude='__pycache__'
  --exclude='checkpoints*'
  --exclude='paper'
  --exclude='*.out'
  --exclude='results_*.json'
  --exclude='.git'
)

if [ "$CLUSTER_HOST" = "<USER>@<CLUSTER-HOST>" ]; then
  echo "[sync] 请先编辑本脚本第 14 行的 CLUSTER_HOST 为你真实的超算登录地址"
  exit 1
fi

if command -v rsync >/dev/null 2>&1; then
  echo "[sync] rsync $LOCAL_DIR/ -> $CLUSTER_HOST:$REMOTE_DIR/"
  rsync -avz "${EXCLUDES[@]}" "$LOCAL_DIR/" "$CLUSTER_HOST:$REMOTE_DIR/"
else
  echo "[sync] rsync 不可用，改用 scp（会顺带传 __pycache__，无害）"
  ssh "$CLUSTER_HOST" "mkdir -p $REMOTE_DIR"
  scp -r \
    "$LOCAL_DIR"/config.py "$LOCAL_DIR"/models.py "$LOCAL_DIR"/experiments.py \
    "$LOCAL_DIR"/ablation.py "$LOCAL_DIR"/train_imagenet.py "$LOCAL_DIR"/vit_probe.py \
    "$LOCAL_DIR"/gradient_conflict.py "$LOCAL_DIR"/utils \
    "$LOCAL_DIR"/slurm_wave0a_epsweep.sh "$LOCAL_DIR"/slurm_wave0c_4m4md.sh \
    "$LOCAL_DIR"/slurm_wave0d_vit.sh "$LOCAL_DIR"/slurm_wave1_zoo.sh \
    "$LOCAL_DIR"/slurm_wave1_grad.sh "$LOCAL_DIR"/requirements.txt \
    "$LOCAL_DIR"/setup_env.sh "$CLUSTER_HOST:$REMOTE_DIR/"
fi

echo "[sync] 完成。在集群上执行: cd ~/meta_uap && ls slurm_wave0a_epsweep.sh"
