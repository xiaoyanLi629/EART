import os
import sys
import torch
import argparse
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np
import warnings
import time
import logging
import torch.nn.functional as F
import csv
import cv2

# 抑制警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Unexpected key\(s\) in state_dict.*")
warnings.filterwarnings("ignore", message=".*Missing key\(s\) in state_dict.*")
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # 禁用albumentations更新检查

# 导入自定义模块
from model_config import create_model_config
from model import create_model
from dataset import get_data_loaders
from utils import (
    seed_everything, save_checkpoint, load_checkpoint, 
    evaluate_model, visualize_predictions, setup_logger,
    DetectionLoss,
    save_all_dataset_visualizations
)
from loss import create_loss_function
from parsers import parse_args
from train_utils import train_one_epoch
from validate import validate
from print_model import print_model_summary
from save_metrics import save_metrics
from training_plot import plot_training_curves
from log import configure_logger
from backbone_freeze import backbone_freeze
from save_history import save_train_history, save_test_history

def main():
    # 开启PyTorch自动异常检测
    torch.autograd.set_detect_anomaly(True)
    
    # 解析命令行参数
    args = parse_args()
    
    # 设置随机种子
    seed_everything(args.seed)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 构建输出目录，使用时间戳避免覆盖
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    output_dir = os.path.join(args.output_dir, f"{args.model_type}_{args.model_size}._{os.path.basename(args.data_dir)}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保metrics目录存在
    metrics_dir = os.path.join(output_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    
    # 设置日志
    logger = configure_logger(args)
    
    # 保存训练参数到文件
    args_dict = vars(args)
    save_metrics(output_dir, args_dict, 'training_args.csv', verbose=False)
    
    # 数据加载器
    logger.debug("准备数据加载器...")
    train_loader, test_loader = get_data_loaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        test_ratio=0.2  # 使用20%作为测试集
    )
    
    # 测试加载器同时用作验证加载器
    val_loader = test_loader
    
    logger.debug(f"训练集样本数: {len(train_loader.dataset)}")
    logger.debug(f"验证/测试集样本数: {len(test_loader.dataset)}")
    
    # 创建模型
    logger.debug(f"创建{args.model_type}模型({args.model_size})...")
    
    # 使用model_config模块中的create_model创建模型
    model = create_model_config(args, device)
    
    # 打印模型摘要和参数数量
    # print_model_summary(model, model_type=args.model_type)
    
    # 记录使用的模块到日志
    if args.model_type == 'embodied_iiet':
        logger.info(f"使用的模块配置 - PIM: {model.use_pim}, SMMM: {model.use_smmm}, CRM: {model.use_crm}")
    elif args.model_type == 'embodied_eart' and hasattr(model, 'use_mcg'):
        logger.info(f"使用的模块配置 - PIM: {model.use_pim}, MCG: {model.use_mcg}, ESA: {model.use_esa}")
        if hasattr(model, 'base_iiet'):
            logger.info(f"基础IIET模块配置 - PIM: {model.base_iiet.use_pim}, SMMM: {model.base_iiet.use_smmm}, CRM: {model.base_iiet.use_crm}")
    
    # 如果使用多GPU进行训练
    if torch.cuda.device_count() > 1 and args.multi_gpu:
        model = nn.DataParallel(model)
    
    # 冻结骨干网络参数（如果指定）
    model = backbone_freeze(model, args)

    # 加载检查点（如果有）
    start_epoch = 0
    best_map = 0.0
    optimizer = None
    
    if args.checkpoint:
        model, optimizer, start_epoch, metrics, best_map = load_checkpoint(model, optimizer, args.checkpoint, device)
    # 配置优化器
    if optimizer is None:
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    # 学习率调度器 - 余弦退火
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.1  # 最小学习率为初始学习率的1/10
    )
    
    # 配置损失函数
    criterion = create_loss_function(args, device, logger)
    
    # 训练和验证历史
    train_losses = []
    val_maps = []
    train_maps = []
    
    # 记录使用的可视化间隔
    logger.debug(f"可视化保存间隔: {args.vis_interval} epoch")

    # 主训练循环
    logger.debug("开始训练...")
    
    # 计算总批次数
    total_batches = len(train_loader) * args.epochs
    
    # 创建总进度条
    with tqdm(total=total_batches, desc="训练进度", bar_format='{l_bar}{bar:20}{r_bar}') as pbar:
        for epoch in range(start_epoch, args.epochs):
            # 训练一个轮次
            train_loss, loss_components = train_one_epoch(
                model, train_loader, optimizer, criterion, device, epoch, args.epochs, 
                pbar=pbar, model_type=args.model_type
            )
            
            # 更新学习率
            scheduler.step()
            
            # 记录训练损失
            train_losses.append(train_loss)
            
            # 记录损失组件到日志文件但不打印到终端
            log_message = f"Epoch {epoch+1}/{args.epochs}, 训练损失: {train_loss:.4f}"
            for name, value in loss_components.items():
                log_message += f", {name}: {value:.4f}"
            
            # 只写入到日志文件，不打印到终端
            logging.getLogger(__name__).debug(log_message)
            
            # 保存训练损失和损失组件到CSV
            train_metrics = {
                'epoch': epoch + 1,
                'loss': train_loss,
                'lr': optimizer.param_groups[0]['lr']
            }
            train_metrics.update(loss_components)
            # 静默保存指标，不打印到终端
            save_metrics(output_dir, train_metrics, 'train_losses.csv', verbose=False)
            
            # 定期验证
            # 按照eval_interval指定的间隔进行验证
            if (epoch + 1) % args.eval_interval == 0 or epoch == args.epochs - 1:
                save_train_history(model, train_loader, val_loader, device, epoch, output_dir, val_maps, train_maps, best_map, args, optimizer, logger)
            
            # 定期保存检查点
            if (epoch + 1) % args.save_interval == 0:
                save_checkpoint(
                    model, optimizer, epoch, val_maps if val_maps else 0.0, best_map,
                    os.path.join(output_dir, 'checkpoints', f'epoch_{epoch+1}.pth')
                )
    
            # 为每vis_interval个epoch保存所有数据集的可视化
            save_all_dataset_visualizations(model, train_loader, val_loader, test_loader, device, epoch, output_dir, vis_interval=args.vis_interval, model_type=args.model_type)
    
    # 绘制训练曲线
    plot_training_curves(train_losses, val_maps, output_dir)
    
    # 在测试集上评估最终模型
    logger.debug("在测试集上评估最终模型...")
    if args.generate_heatmap:
        logger.debug("同时生成热力图（该过程可能需要较长时间）...")
    save_test_history(model, test_loader, device, args.epochs, output_dir, val_maps, train_maps, best_map, args, timestamp, logger)
    
    # 可视化一些测试结果
    logger.debug("可视化测试结果...")
    logger.debug("跳过测试结果可视化 - 功能尚未实现")
    logger.debug("训练完成!")

if __name__ == "__main__":
    main() 