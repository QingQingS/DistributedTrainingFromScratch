#!/bin/bash
# 如果被 `sh run.sh ...` 调用，自动切换到 bash 重新执行。
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

# ============================================================
# 验证 & 训练 启动脚本
# ============================================================
#
# 用法:
#   sh run.sh test  2           # 运行 TP 模块单元测试
#   sh run.sh test_model      # 运行 Transformer 集成测试
#   sh run.sh train            # 训练 (small 配置)
#   sh run.sh train_ddp        # 原生 DDP 对比训练 (同参数量)
#   sh run.sh train --config debug --max_steps 50
#
#   ./run.sh test 2           # 指定 GPU 数
#   ./run.sh train 4 --config medium
#   ./run.sh train_ddp 4 --config medium
#
# ============================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-test}"
shift || true

# 检查第一个剩余参数是否是数字 (GPU 数)
NGPU=""
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    NGPU=$1
    shift
fi

if [ -z "$NGPU" ]; then
    NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
fi

echo "============================================"
echo "  Mode: $MODE"
echo "  GPUs: $NGPU"
echo "============================================"

case "$MODE" in
    test)
        torchrun --standalone --nproc_per_node="$NGPU" test_tp_verify.py
        ;;
    test_model)
        torchrun --standalone --nproc_per_node="$NGPU" test_transformer.py
        ;;
    train)
        torchrun --standalone --nproc_per_node="$NGPU" train.py "$@"
        ;;
    train_ddp)
        torchrun --standalone --nproc_per_node="$NGPU" train_ddp.py "$@"
        ;;
    *)
        echo "Unknown mode: $MODE"
        echo "Usage: ./run.sh {test|test_model|train|train_ddp} [num_gpus] [args...]"
        exit 1
        ;;
esac
