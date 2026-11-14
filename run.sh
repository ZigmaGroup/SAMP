#!/bin/bash

# SecureAgg 运行脚本
# 使用方法: ./run.sh [方案编号]
# 方案1: 标准CKKS
# 方案2: 标准Paillier/BatchCrypt
# 方案3: 门限Paillier (推荐)
# 方案4: 门限CKKS
# 方案5: 不使用加密

# 进入项目目录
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

# 根据参数选择方案
SCHEME=${1:-1}

case $SCHEME in
    1)
        echo " 运行方案1: 标准CKKS加密训练"
        python main.py \
            --dataset MNIST \
            --n_clients 8 \
            --epochs 50 \
            --enc True \
            --algorithm ckks \
            --isBatch True \
            --enc_batch_size 4096 \
            --cuda True
        ;;
    2)
        echo " 运行方案2: 标准Paillier/BatchCrypt"
        python main.py \
            --dataset MNIST \
            --n_clients 8 \
            --epochs 50 \
            --enc True \
            --algorithm paillier \
            --isBatch True \
            --enc_batch_size 4096 \
            --quan_bits 16 \
            --cuda True
        ;;
    3)
        echo " 运行方案3: 门限Paillier (推荐)"
        python main.py \
            --dataset MNIST \
            --n_clients 8 \
            --epochs 50 \
            --enc True \
            --algorithm paillier \
            --use_threshold True \
            --threshold 5 \
            --isBatch True \
            --enc_batch_size 4096 \
            --quan_bits 16 \
            --cuda True
        ;;
    4)
        echo " 运行方案4: 门限CKKS"
        python main.py \
            --dataset MNIST \
            --n_clients 8 \
            --epochs 50 \
            --enc True \
            --algorithm ckks \
            --use_threshold True \
            --threshold 5 \
            --isBatch True \
            --enc_batch_size 4096 \
            --cuda True
        ;;
    5)
        echo " 运行方案5: 不使用加密 (基准对比)"
        python main.py \
            --dataset MNIST \
            --n_clients 8 \
            --epochs 50 \
            --enc False \
            --cuda True
        ;;
    *)
        echo " 无效的方案编号: $SCHEME"
        echo "使用方法: ./run.sh [1-5]"
        echo ""
        echo "方案说明:"
        echo "  1 - 标准CKKS加密训练"
        echo "  2 - 标准Paillier/BatchCrypt"
        echo "  3 - 门限Paillier (推荐)"
        echo "  4 - 门限CKKS"
        echo "  5 - 不使用加密"
        exit 1
        ;;
esac

echo ""
echo " 训练完成！日志保存在 log/ 目录"

