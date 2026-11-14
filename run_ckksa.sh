#!/bin/bash

# CKKSA 运行脚本
# CKKS-based Encrypted Asynchronous SGD

cd "$(dirname "$0")"

# 激活虚拟环境
if [ -d "venv" ]; then
    source venv/bin/activate
    echo " 虚拟环境已激活"
else
    echo "  虚拟环境不存在，请先安装依赖"
    exit 1
fi

# 创建必要目录
mkdir -p data_dir log
echo " 目录已创建"

# 解析参数
MODE=${1:-mock}  # mock 或 real

if [ "$MODE" == "mock" ]; then
    echo " 运行 CKKSA - Phase 1: MockCKKSA (恒等映射验证)"
    python -m ckksa.main \
        --dataset MNIST \
        --n-clients 4 \
        --steps 50 \
        --num-partitions 4 \
        --batch-size 64 \
        --lr 0.001 \
        --mock \
        --cuda \
        --log-interval 10
elif [ "$MODE" == "real" ]; then
    echo " 运行 CKKSA - Phase 2: RealCKKSA (TenSEAL)"
    python -m ckksa.main \
        --dataset MNIST \
        --n-clients 4 \
        --steps 50 \
        --num-partitions 4 \
        --batch-size 64 \
        --lr 0.001 \
        --poly-modulus-degree 8192 \
        --cuda \
        --log-interval 10
else
    echo " 无效的模式: $MODE"
    echo "使用方法: ./run_ckksa.sh [mock|real]"
    echo ""
    echo "模式说明:"
    echo "  mock - Phase 1: MockCKKSA (恒等映射，验证逻辑)"
    echo "  real - Phase 2: RealCKKSA (真实CKKS加密)"
    exit 1
fi

echo ""
echo " CKKSA 训练完成！"

