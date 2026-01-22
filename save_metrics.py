import os
import csv

def save_metrics(output_dir, metrics_dict, filename, verbose=True):
    """
    保存指标到CSV文件
    
    参数:
        output_dir: 输出目录
        metrics_dict: 包含指标的字典
        filename: 文件名
        verbose: 是否打印到终端
    """
    # 确保目录存在
    metrics_dir = os.path.join(output_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    
    file_path = os.path.join(metrics_dir, filename)
    
    # 检查文件是否存在，如果不存在则创建并写入表头
    file_exists = os.path.isfile(file_path)
    
    with open(file_path, 'a', newline='') as csvfile:
        fieldnames = list(metrics_dict.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(metrics_dict)
    
    if verbose:
        print(f"指标已保存到 {file_path}")