import os
import matplotlib.pyplot as plt
import numpy as np

def plot_training_curves(train_losses, val_maps, output_dir):
    """
    绘制训练曲线并保存到文件
    
    参数:
        train_losses: 训练损失列表
        val_maps: 验证mAP列表
        output_dir: 输出目录
    """
    plt.figure(figsize=(15, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    # mAP曲线
    if val_maps:
        plt.subplot(1, 2, 2)
        # 修复：确保x和y具有相同的维度
        actual_eval_points = len(val_maps)
        if len(train_losses) > 0:
            # 使用等间隔的评估点
            x_vals = np.linspace(0, len(train_losses)-1, actual_eval_points)
            plt.plot(x_vals, val_maps)
        else:
            plt.plot(val_maps)  # 如果没有训练损失数据，直接绘制验证MAP
            
        plt.title('Validation mAP')
        plt.xlabel('Epoch')
        plt.ylabel('mAP')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'))
    plt.close()
    
    # 保存训练数据到文本文件，方便后续分析
    metrics_dir = os.path.join(output_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    
    # 保存训练损失
    with open(os.path.join(metrics_dir, 'train_losses.txt'), 'w') as f:
        for epoch, loss in enumerate(train_losses):
            f.write(f"{epoch+1},{loss}\n")
    
    # 保存验证mAP
    if val_maps:
        with open(os.path.join(metrics_dir, 'val_maps.txt'), 'w') as f:
            # 计算实际评估点对应的epoch
            epochs_per_eval = len(train_losses) / len(val_maps)
            for i, val_map in enumerate(val_maps):
                epoch = int(i * epochs_per_eval + 1)  # 对应的epoch
                f.write(f"{epoch},{val_map}\n")