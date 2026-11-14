# BBGLR Secure Aggregation Protocol

## 概述

BBGLR (Bonawitz-style Secure Aggregation) 是一个基于掩码的安全聚合协议，使用 pairwise mask 和 secret sharing 来保护客户端更新的隐私。

## 核心特性

- **Pairwise Masks**: 每对客户端通过密钥协商生成共享掩码，在聚合时相互抵消
- **Self-Mask**: 每个客户端生成自掩码，使用 Shamir 秘密共享分发给其他客户端
- **Dropout Recovery**: 通过秘密共享重构掉线客户端的自掩码
- **隐私保护**: 服务器只能看到掩码后的更新，无法恢复单个客户端更新

## 快速开始

### 安装依赖

```bash
pip install numpy cryptography
```

### 运行模拟

```bash
python -m src.bbglr.simulate --n 8 --t 3 --dim 1000 --dropout 2
```

### 运行测试

```bash
python -m src.bbglr.tests
```

## 代码结构

```
src/bbglr/
  ├── protocol.py        # 协议核心逻辑（客户端/服务器状态机）
  ├── crypto.py          # 密钥协商、PRG、Shamir( t-of-n )、序列化
  ├── simulate.py        # 本地模拟：n 个客户端 + 1 个服务器，支持随机掉线
  ├── tests.py           # 最小单元测试：正确性/掉线/隐私基本检查
  └── requirements.txt   # 最小依赖
```

## 协议流程

1. **Round 0**: 服务器广播参与者列表和轮次 ID
2. **Round 1 (Upload)**:
   - 客户端上传掩码后的更新：`masked_update = w_i + Σ_j sgn(i,j)*mask_ij + b_i`
   - 同时上传自掩码 b_i 的秘密共享份额
3. **Round 2 (Unmask)**:
   - 在线客户端提供去掩码信息
   - 掉线客户端的自掩码通过秘密共享重构
4. **Finalize**: 服务器计算聚合结果 ∑w_i

## 模拟设置

本地模拟使用明文内存对象传递秘密共享份额，并在服务器端执行去掩码。
Shamir 运算采用素数域；输入范围和浮点转换精度影响可恢复数值。

