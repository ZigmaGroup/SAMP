"""
SAMP Sensitivity 实验结果导出工具
从结果文件解析数据并导出为 Excel 格式
"""
import argparse
import re
import os
import pandas as pd
from datetime import datetime


def parse_samp_sensitivity_results(log_file_path):
    """
    从 SAMP sensitivity 结果文件解析数据
    
    Args:
        log_file_path: 结果文件路径
        
    Returns:
        包含实验结果的列表
    """
    results = []
    
    with open(log_file_path, 'r') as f:
        content = f.read()
        
        # 解析每个配置的结果
        # 格式: n=X, t=Y:\n  Aggregation Time: Z.ZZZZs (±...)s\n  Communication: W.WWWW MB (±...) MB
        pattern = r'n=(\d+), t=(\d+):\s*\n\s*Aggregation Time: ([\d.]+)s.*?Communication: ([\d.]+) MB'
        matches = re.findall(pattern, content, re.DOTALL)
        
        for match in matches:
            n, t, avg_time, avg_comm = match
            results.append({
                'n': int(n),
                't': int(t),
                'avg_time': float(avg_time),
                'avg_comm': float(avg_comm)
            })
        
        # 如果没有找到匹配，尝试另一种格式
        if not results:
            # 尝试解析标准格式
            pattern2 = r'n=(\d+), t=(\d+):\s*\n\s*Aggregation Time: ([\d.]+)s.*?Communication: ([\d.]+) MB'
            matches2 = re.findall(pattern2, content)
            for match in matches2:
                n, t, avg_time, avg_comm = match
                results.append({
                    'n': int(n),
                    't': int(t),
                    'avg_time': float(avg_time),
                    'avg_comm': float(avg_comm)
                })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='导出 SAMP Sensitivity 结果为 Excel 格式')
    parser.add_argument('--log-file', type=str, default='log/samp_sensitivity_results.txt',
                       help='SAMP sensitivity 结果文件路径')
    parser.add_argument('--output-file', type=str, default=None,
                       help='输出 Excel 文件路径（如果不指定，将自动生成带时间戳的文件名）')
    parser.add_argument('--dataset', type=str, default='MNIST',
                       help='数据集名称')
    parser.add_argument('--n-runs', type=int, default=5,
                       help='每个配置的运行次数')
    
    args = parser.parse_args()
    
    # 自动生成带时间戳的输出文件名（如果未指定）
    if args.output_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = 'results'
        os.makedirs(output_dir, exist_ok=True)
        args.output_file = os.path.join(output_dir, f"SAMP_Sensitivity_Results_{timestamp}.xlsx")
        print(f" 自动生成的输出文件路径: {args.output_file}")
    
    # 检查输入文件是否存在
    if not os.path.exists(args.log_file):
        print(f"Error: Input file not found: {args.log_file}")
        return
    
    # 解析结果
    results = parse_samp_sensitivity_results(args.log_file)
    
    if not results:
        print(f"Warning: No results found in {args.log_file}")
        print("Please ensure the file contains results in the expected format.")
        return
    
    # 创建输出目录
    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 创建 DataFrame
    df = pd.DataFrame(results)
    df = df.sort_values('n')  # 按 n 排序
    
    # 导出为 Excel
    with pd.ExcelWriter(args.output_file, engine='openpyxl') as writer:
        # Sheet 1: 主要结果
        df.to_excel(writer, sheet_name='Sensitivity Results', index=False)
        
        # Sheet 2: 摘要
        summary_data = {
            'Parameter': ['Experiment Type', 'Dataset', 'Runs per Config', 'Dropout Model', 'Total Configurations'],
            'Value': [
                'SAMP Sensitivity',
                args.dataset,
                args.n_runs,
                'At most 1 client per round',
                len(results)
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Sheet 3: LaTeX 表格代码
        latex_table = []
        latex_table.append("\\begin{table}[t]")
        latex_table.append("\\centering")
        latex_table.append("\\small")
        latex_table.append("\\caption{Sensitivity of SAMP to the number of participating clients $n$.")
        latex_table.append("The threshold parameter is set to $t=\\lceil n/3 \\rceil$ for all settings.")
        latex_table.append("We report per-round aggregation overhead under client dropouts.}")
        latex_table.append("\\label{tab:sensitivity}")
        latex_table.append("\\begin{tabular}{c|c|c|c}")
        latex_table.append("\\toprule")
        latex_table.append("\\textbf{Setting} &")
        latex_table.append("\\textbf{$n$} &")
        latex_table.append("\\textbf{Agg. Time (s)} &")
        latex_table.append("\\textbf{Comm. (MB)} \\\\")
        latex_table.append("\\midrule")
        latex_table.append("\\multirow{4}{*}{SAMP}")
        
        for _, row in df.iterrows():
            latex_table.append(f" & {int(row['n'])}  & {row['avg_time']:.4f} & {row['avg_comm']:.4f} \\\\")
        
        latex_table.append("\\bottomrule")
        latex_table.append("\\end{tabular}")
        latex_table.append("\\end{table}")
        
        latex_df = pd.DataFrame({'LaTeX Code': latex_table})
        latex_df.to_excel(writer, sheet_name='LaTeX Table', index=False)
    
    print(f" Results exported to: {args.output_file}")
    print(f"\nSummary:")
    print(f"  - Total configurations: {len(results)}")
    print(f"  - Client scales tested: {sorted(df['n'].unique().tolist())}")
    print(f"\nResults preview:")
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()

