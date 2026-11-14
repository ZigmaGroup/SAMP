"""
工具函数：将训练结果导出为 Excel (xlsx) 格式
"""
import pandas as pd
import os
from typing import List, Dict, Optional


def export_training_results_to_excel(
    results: Dict,
    output_file: str,
    dataset: str,
    algorithm: str,
    use_threshold: bool = False
):
    """
    将训练结果导出为 Excel 文件
    
    Args:
        results: 包含训练结果的字典，应包含：
            - epochs: epoch 列表
            - accuracy: 准确率列表
            - loss: 损失列表
            - time_cost: 累计时间列表（可选，形如: 从开始到第 k 轮的总时间）
            - agg_time: 每轮聚合时间列表（可选）
            - encryption_time: 加密时间列表（可选）
            - decryption_time: 解密时间列表（可选）
        output_file: 输出文件路径
        dataset: 数据集名称
        algorithm: 加密算法名称
        use_threshold: 是否使用门限加密
    """
    # 获取基础长度（以 epochs 或 accuracy 为准）
    base_length = len(results.get('epochs', results.get('accuracy', [])))
    
    # 创建 DataFrame
    data = {
        'Epoch': results.get('epochs', list(range(1, base_length + 1))),
        'Accuracy (%)': results.get('accuracy', []),
        'Loss': results.get('loss', [])
    }
    
    # 确保所有列的长度一致
    # 如果 loss 中有 None，需要处理
    if len(data['Loss']) < base_length:
        data['Loss'] = data['Loss'] + [None] * (base_length - len(data['Loss']))
    elif len(data['Loss']) > base_length:
        data['Loss'] = data['Loss'][:base_length]
    
    # 添加可选字段，确保长度一致
    if 'time_cost' in results:
        time_costs = results['time_cost']
        if len(time_costs) == base_length:
            data['Cumulative Time (s)'] = time_costs
        elif len(time_costs) > base_length:
            data['Cumulative Time (s)'] = time_costs[:base_length]
        else:
            # 如果长度不足，用最后一个值填充
            data['Cumulative Time (s)'] = time_costs + [time_costs[-1]] * (base_length - len(time_costs)) if time_costs else [None] * base_length
    
    if 'agg_time' in results:
        agg_times = results['agg_time']
        if len(agg_times) == base_length:
            data['Aggregation Time (s)'] = agg_times
        elif len(agg_times) > base_length:
            data['Aggregation Time (s)'] = agg_times[:base_length]
        else:
            data['Aggregation Time (s)'] = agg_times + [None] * (base_length - len(agg_times))
    
    # 处理加密/解密时间：如果长度不匹配，计算每个 epoch 的平均值
    if 'encryption_time' in results:
        enc_times = results['encryption_time']
        if len(enc_times) == base_length:
            data['Encryption Time (s)'] = enc_times
        else:
            # 假设每个 epoch 有 n_clients 个加密时间记录
            # 计算每个 epoch 的平均值
            n_clients = len(enc_times) // base_length if base_length > 0 else 1
            if n_clients > 0 and len(enc_times) == base_length * n_clients:
                # 按 epoch 分组并计算平均值
                avg_enc_times = []
                for i in range(base_length):
                    epoch_enc_times = enc_times[i * n_clients:(i + 1) * n_clients]
                    avg_enc_times.append(sum(epoch_enc_times) / len(epoch_enc_times) if epoch_enc_times else None)
                data['Encryption Time (s)'] = avg_enc_times
            else:
                # 如果无法分组，只取前 base_length 个
                data['Encryption Time (s)'] = enc_times[:base_length] if len(enc_times) >= base_length else enc_times + [None] * (base_length - len(enc_times))
    
    if 'decryption_time' in results:
        dec_times = results['decryption_time']
        if len(dec_times) == base_length:
            data['Decryption Time (s)'] = dec_times
        else:
            # 假设每个 epoch 有 n_clients 个解密时间记录
            n_clients = len(dec_times) // base_length if base_length > 0 else 1
            if n_clients > 0 and len(dec_times) == base_length * n_clients:
                # 按 epoch 分组并计算平均值
                avg_dec_times = []
                for i in range(base_length):
                    epoch_dec_times = dec_times[i * n_clients:(i + 1) * n_clients]
                    avg_dec_times.append(sum(epoch_dec_times) / len(epoch_dec_times) if epoch_dec_times else None)
                data['Decryption Time (s)'] = avg_dec_times
            else:
                # 如果无法分组，只取前 base_length 个
                data['Decryption Time (s)'] = dec_times[:base_length] if len(dec_times) >= base_length else dec_times + [None] * (base_length - len(dec_times))
    
    if 'ciphertext_size' in results:
        cipher_sizes = results['ciphertext_size']
        if len(cipher_sizes) == base_length:
            data['Ciphertext Size (MB)'] = cipher_sizes
        elif len(cipher_sizes) > base_length:
            data['Ciphertext Size (MB)'] = cipher_sizes[:base_length]
        else:
            data['Ciphertext Size (MB)'] = cipher_sizes + [None] * (base_length - len(cipher_sizes))
    
    # 确保所有列的长度都等于 base_length
    for key in data:
        if len(data[key]) != base_length:
            if len(data[key]) < base_length:
                data[key] = data[key] + [None] * (base_length - len(data[key]))
            else:
                data[key] = data[key][:base_length]
    
    df = pd.DataFrame(data)
    
    # 创建 Excel writer
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 写入训练结果
        df.to_excel(writer, sheet_name='Training Results', index=False)
        
        # 创建摘要表
        summary_data = {
            'Parameter': [
                'Dataset',
                'Algorithm',
                'Use Threshold',
                'Total Epochs', 
                'Final Accuracy (%)',
                'Final Loss',
                'Total Time (s)',
                'Avg Aggregation Time (s)'
            ],
            'Value': [
                dataset,
                algorithm,
                'Yes' if use_threshold else 'No',
                len(results.get('accuracy', [])),
                results.get('accuracy', [])[-1] if results.get('accuracy') else 'N/A',
                results.get('loss', [])[-1] if results.get('loss') else 'N/A',
                results.get('time_cost', [])[-1] if results.get('time_cost') else 'N/A',
                (sum(results.get('agg_time', [])) / len(results.get('agg_time', []))
                 if results.get('agg_time') else 'N/A')
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
    
    print(f"Results exported to {output_file}")


def export_ckksa_results_to_excel(
    results: Dict,
    output_file: str,
    dataset: str,
    mode: str = 'mock'
):
    """
    将 CKKSA 训练结果导出为 Excel 文件
    
    Args:
        results: 包含训练结果的字典
        output_file: 输出文件路径
        dataset: 数据集名称
        mode: 'mock' 或 'real'
    """
    # 创建 DataFrame
    data = {
        'Step': results.get('steps', []),
        'Client ID': results.get('client_ids', []),
        'Update Count': results.get('update_counts', []),
        'Pull Count': results.get('pull_counts', []),
        'Gradient Norm': results.get('gradient_norms', []),
        'Update Norm': results.get('update_norms', [])
    }
    
    df = pd.DataFrame(data)
    
    # 创建 Excel writer
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 写入训练结果
        df.to_excel(writer, sheet_name='Training Steps', index=False)
        
        # 创建客户端统计表
        if 'client_stats' in results:
            client_stats_df = pd.DataFrame(results['client_stats'])
            client_stats_df.to_excel(writer, sheet_name='Client Statistics', index=False)
        
        # 创建服务器统计表
        if 'server_stats' in results:
            server_stats_df = pd.DataFrame([results['server_stats']])
            server_stats_df.to_excel(writer, sheet_name='Server Statistics', index=False)
        
        # 创建摘要表
        summary_data = {
            'Parameter': ['Dataset', 'Mode', 'Number of Clients', 'Total Steps',
                         'Number of Partitions', 'Learning Rate'],
            'Value': [
                dataset,
                mode.upper(),
                results.get('n_clients', 'N/A'),
                results.get('total_steps', 'N/A'),
                results.get('num_partitions', 'N/A'),
                results.get('learning_rate', 'N/A')
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
    
    print(f"CKKSA results exported to {output_file}")

