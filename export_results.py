"""
训练结果导出工具
从日志文件解析结果并导出为 Excel 格式
"""
import argparse
import re
import os
import sys
import glob
from datetime import datetime
from utils.export_results import export_training_results_to_excel, export_ckksa_results_to_excel


def parse_sync_fed_log(log_file_path):
    """
    解析同步联邦学习的日志文件
    
    Args:
        log_file_path: 日志文件路径
        
    Returns:
        包含训练结果的字典
    """
    epochs = []
    accuracy = []
    loss = []
    encryption_times = []
    decryption_times = []
    time_costs = []      # 累积总时间（来自日志中的 time:XXXs）
    agg_times = []       # 每轮聚合时间（来自 [Epoch k] Aggregation time: Y.YYYs）
    
    with open(log_file_path, 'r') as f:
        for line in f:
            # 解析准确率和损失（两种格式）:
            # 1) 加密方案: "Server epoch X, Clients accuracy:A, loss:L%" (CKKS格式，accuracy后是逗号)
            # 2) 加密方案: "epoch X, Clients accuracy:A%, loss:L" (其他格式，accuracy后是%)
            # 3) FedAvg 明文: "epoch X, Clients accuracy:A%"
            # 使用更宽松的匹配，允许前后有任意字符（如星号）
            full_match = re.search(r'.*Server epoch (\d+), Clients accuracy:([\d.]+), loss:([\d.]+)%.*', line)
            if not full_match:
                # 尝试其他格式：accuracy 后面是 %
                full_match = re.search(r'.*epoch (\d+), Clients accuracy:([\d.]+)%, loss:([\d.]+)%.*', line)
            short_match = re.search(r'.*epoch (\d+), Clients accuracy:([\d.]+)%.*', line)

            if full_match:
                epochs.append(int(full_match.group(1)))
                accuracy.append(float(full_match.group(2)))
                loss.append(float(full_match.group(3)))
            elif short_match:
                epochs.append(int(short_match.group(1)))
                accuracy.append(float(short_match.group(2)))
                # 对于没有显式 loss 的情况，用 None 占位，后续导出时可忽略或留空
                loss.append(None)
            
            # 解析加密时间
            enc_match = re.search(r'id:(\d+),enc time:([\d.]+)', line)
            if enc_match:
                encryption_times.append(float(enc_match.group(2)))
            
            # 解析解密时间
            dec_match = re.search(r'id:(\d+),dec time:([\d.]+)', line)
            if dec_match:
                decryption_times.append(float(dec_match.group(2)))
            
            # 解析聚合时间: "[Epoch k] Aggregation time: 0.0128s"
            agg_match = re.search(r'\[Epoch (\d+)\] Aggregation time:\s*([\d.]+)s', line)
            if agg_match:
                agg_times.append(float(agg_match.group(2)))
            
            # 解析总时间（从训练开始到当前 epoch 的累计时间）
            time_match = re.search(r'time:([\d.]+)s', line)
            if time_match:
                time_costs.append(float(time_match.group(1)))
    
    results = {
        'epochs': epochs,
        'accuracy': accuracy,
        'loss': loss
    }
    
    if encryption_times:
        results['encryption_time'] = encryption_times
    if decryption_times:
        results['decryption_time'] = decryption_times
    if time_costs:
        results['time_cost'] = time_costs
    if agg_times:
        results['agg_time'] = agg_times
    
    return results


def main():
    parser = argparse.ArgumentParser(description='导出训练结果为 Excel 格式')
    parser.add_argument('--log-file', type=str, default=None,
                       help='日志文件路径 (例如: log/MNIST_CKKS.log)。如果不指定，将根据其他参数自动生成')
    parser.add_argument('--output-file', type=str, default=None,
                       help='输出 Excel 文件路径 (例如: results/MNIST_CKKS.xlsx)。如果不指定，将根据其他参数自动生成')
    parser.add_argument('--dataset', type=str, required=True,
                       help='数据集名称')
    parser.add_argument('--algorithm', type=str, required=True,
                       choices=['ckks', 'paillier', 'bfv', 'fedavg'],
                       help='加密算法')
    parser.add_argument('--use-threshold', action='store_true',
                       help='是否使用门限加密')
    parser.add_argument('--is-batch', action='store_true',
                       help='是否使用批处理（仅对 Paillier 有效）')
    parser.add_argument('--mode', type=str, choices=['sync', 'ckksa'],
                       default='sync',
                       help='训练模式: sync (同步) 或 ckksa (异步)')
    
    args = parser.parse_args()
    
    # 自动生成日志文件名（如果未指定）
    if args.log_file is None:
        from utils.util import get_scheme_name
        class FakeArgs:
            def __init__(self):
                self.enc = args.algorithm != 'fedavg'
                self.algorithm = args.algorithm
                self.use_threshold = args.use_threshold
                self.isBatch = args.is_batch
        fake_args = FakeArgs()
        scheme_name = get_scheme_name(fake_args)
        log_dir = 'log'
        
        # 尝试匹配带时间戳的日志文件（最新的）
        pattern = os.path.join(log_dir, f"{args.dataset}_{scheme_name}_*.log")
        matching_files = glob.glob(pattern)
        
        if matching_files:
            # 按修改时间排序，选择最新的
            matching_files.sort(key=os.path.getmtime, reverse=True)
            args.log_file = matching_files[0]
            print(f" 找到最新的日志文件: {args.log_file}")
        else:
            # 如果没有找到带时间戳的文件，尝试不带时间戳的（向后兼容）
            fallback_file = os.path.join(log_dir, f"{args.dataset}_{scheme_name}.log")
            if os.path.exists(fallback_file):
                args.log_file = fallback_file
                print(f" 使用旧格式日志文件: {args.log_file}")
            else:
                print(f" 错误: 未找到日志文件")
                print(f"   搜索模式: {pattern}")
                print(f"   或旧格式: {fallback_file}")
                print(f"   请确保已经运行训练并生成了日志文件")
                sys.exit(1)
    else:
        print(f" 使用指定的日志文件: {args.log_file}")
    
    # 自动生成输出文件名（如果未指定）
    if args.output_file is None:
        from utils.util import get_scheme_name
        class FakeArgs:
            def __init__(self):
                self.enc = args.algorithm != 'fedavg'
                self.algorithm = args.algorithm
                self.use_threshold = args.use_threshold
                self.isBatch = args.is_batch
        fake_args = FakeArgs()
        scheme_name = get_scheme_name(fake_args)
        output_dir = 'results'
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成带时间戳的输出文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output_file = os.path.join(output_dir, f"{args.dataset}_{scheme_name}_{timestamp}.xlsx")
        print(f" 自动生成的输出文件路径: {args.output_file}")
    
    # 检查日志文件是否存在
    if not os.path.exists(args.log_file):
        print(f" 错误: 日志文件不存在: {args.log_file}")
        print(f"   请确保已经运行训练并生成了日志文件")
        print(f"   或者检查日志文件路径是否正确")
        print(f"   提示: 日志文件现在按方案命名，格式为: log/<dataset>_<scheme>_<timestamp>.log")
        sys.exit(1)
    
    # 创建输出目录
    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    if args.mode == 'sync':
        # 解析同步联邦学习日志
        results = parse_sync_fed_log(args.log_file)
        
        # 导出为 Excel
        # 对于 FedAvg，use_threshold 应该始终为 False
        use_threshold = args.use_threshold if args.algorithm != 'fedavg' else False
        algorithm = args.algorithm if args.algorithm != 'fedavg' else 'FedAvg'
        
        export_training_results_to_excel(
            results=results,
            output_file=args.output_file,
            dataset=args.dataset,
            algorithm=algorithm,
            use_threshold=use_threshold
        )
    else:
        # CKKSA 模式（需要手动收集数据）
        print("CKKSA 模式需要从训练过程中收集数据")
        print("请参考 ckksa/main.py 中的统计信息收集")
    
    print(f" 结果已导出到: {args.output_file}")


if __name__ == '__main__':
    main()

