import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob
from tqdm import tqdm
import logging
import json

from model import create_model
from dataset import PoppyDataset
from utils import (
    setup_logger, seed_everything, load_checkpoint, 
    evaluate_model, visualize_predictions, compute_detection_metrics
)
from heatmaps import generate_and_save_heatmaps
from torch.utils.data import DataLoader

def find_model_checkpoints(results_dir):
    """在结果目录中查找所有模型的最佳检查点"""
    model_checkpoints = []
    logger = logging.getLogger(__name__)
    
    # 查找所有模型目录
    model_dirs = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
    
    for model_dir in model_dirs:
        # 检查是否存在检查点目录
        checkpoint_dir = os.path.join(results_dir, model_dir, 'checkpoints')
        if os.path.exists(checkpoint_dir):
            # 检查是否存在best_model.pth
            best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
            if os.path.exists(best_model_path):
                # 从目录名称中提取模型类型和大小
                model_info = model_dir.split('_')
                model_type = 'basic'  # 默认为basic类型
                model_size = 'tiny'   # 默认为tiny大小
                img_size = 224        # 默认图像大小为224
                
                # 尝试解析模型类型和大小
                if len(model_info) >= 1:
                    # 处理包含点号的格式，如 'basic.tiny'
                    if '.' in model_info[0]:
                        parts = model_info[0].split('.')
                        if len(parts) >= 2:
                            model_type = parts[0]  # 例如 'basic'
                            model_size = parts[1]  # 例如 'tiny'
                    # 处理下划线格式，如 'basic_tiny'
                    elif len(model_info) >= 2:
                        model_type = model_info[0]  # 例如 'basic'
                        model_size = model_info[1]  # 例如 'tiny'
                
                # 尝试从日志文件获取图像大小
                log_file = os.path.join(results_dir, model_dir, 'train.log')
                if os.path.exists(log_file):
                    try:
                        with open(log_file, 'r') as f:
                            for line in f:
                                if '图像大小:' in line:
                                    # 尝试解析图像大小，例如 "图像大小: 224 x 224"
                                    size_info = line.split('图像大小:')[1].strip()
                                    img_size = int(size_info.split(' x ')[0])
                                    logger.info(f"从日志文件解析到图像大小: {img_size}")
                                    break
                    except Exception as e:
                        logger.warning(f"无法从日志文件解析图像大小: {str(e)}")
                
                # 记录模型信息
                logger.info(f"找到模型: {model_dir}, 解析为模型类型: {model_type}, 大小: {model_size}, 图像大小: {img_size}")
                
                model_checkpoints.append({
                    'dir_name': model_dir,
                    'model_type': model_type,
                    'model_size': model_size,
                    'img_size': img_size,
                    'checkpoint_path': best_model_path
                })
    
    return model_checkpoints

def evaluate_models(test_dir, results_dir, output_dir, generate_heatmaps=False, 
                  iou_threshold=0.1, confidence_threshold=0.3, img_size=384, batch_size=8):
    """评估所有模型并生成报告"""
    # 设置日志
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(output_dir)
    logger.info(f"开始评估模型，测试数据目录: {test_dir}")
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")
    
    # 查找所有模型检查点
    model_checkpoints = find_model_checkpoints(results_dir)
    logger.info(f"找到 {len(model_checkpoints)} 个模型检查点")
    
    # 初始化结果字典
    evaluation_results = {}
    
    # 遍历每个模型并评估
    for model_info in model_checkpoints:
        model_dir_name = model_info['dir_name']
        model_type = model_info['model_type']
        model_size = model_info['model_size']
        model_img_size = model_info['img_size']  # 使用模型原始的图像大小
        checkpoint_path = model_info['checkpoint_path']
        
        logger.info(f"\n正在评估模型: {model_dir_name}")
        logger.info(f"模型类型: {model_type}, 模型大小: {model_size}, 图像大小: {model_img_size}")
        logger.info(f"检查点路径: {checkpoint_path}")
        
        try:
            # 创建特定大小的测试数据集
            test_dataset = PoppyDataset(
                root_dir=os.path.dirname(test_dir),  # 使用test目录的父目录
                image_size=model_img_size,  # 使用模型对应的图像大小
                mode='test',
                max_boxes=20
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
            
            logger.info(f"测试集大小: {len(test_dataset)}张图像, 图像大小: {model_img_size}x{model_img_size}")
            
            # 创建模型
            model = create_model(
                model_type=model_type,
                model_size=model_size,
                img_size=model_img_size,  # 使用模型对应的图像大小
                max_detections=20,
                pretrained=False  # 不使用预训练，因为我们会加载检查点
            )
            model = model.to(device)
            
            # 加载检查点
            model, _, epoch, metrics, best_map = load_checkpoint(model, None, checkpoint_path, device)
            logger.info(f"成功加载检查点，轮次: {epoch}, 最佳mAP: {best_map:.4f}")
            
            # 为该模型创建输出目录
            model_output_dir = os.path.join(output_dir, model_dir_name)
            os.makedirs(model_output_dir, exist_ok=True)
            
            # 存储评估结果
            model_metrics = evaluate_single_model(
                model, test_loader, device, model_type, model_output_dir,
                iou_threshold, confidence_threshold, generate_heatmaps
            )
            
            # 保存到结果字典
            evaluation_results[model_dir_name] = {
                'model_type': model_type,
                'model_size': model_size,
                'img_size': model_img_size,
                'checkpoint_epoch': epoch,
                'metrics': model_metrics
            }
            
            # 保存评估结果到文件
            metrics_file = os.path.join(model_output_dir, 'evaluation_metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(model_metrics, f, indent=4)
            
            logger.info(f"评估结果已保存到: {metrics_file}")
            
        except Exception as e:
            logger.error(f"评估模型 {model_dir_name} 时出错: {str(e)}")
            logger.error(f"错误详情:", exc_info=True)
    
    # 生成比较报告
    generate_comparison_report(evaluation_results, output_dir)
    
    return evaluation_results

def evaluate_single_model(model, test_loader, device, model_type, output_dir,
                        iou_threshold=0.1, confidence_threshold=0.3, generate_heatmaps=False):
    """评估单个模型并返回指标"""
    logger = logging.getLogger(__name__)
    
    # 创建可视化目录
    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    if generate_heatmaps:
        heatmap_dir = os.path.join(output_dir, 'heatmaps')
        os.makedirs(heatmap_dir, exist_ok=True)
    
    model.eval()
    all_predictions = []
    all_targets = []
    inference_times = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="评估中")):
            images = batch['image'].to(device)
            targets = batch['boxes'].to(device)
            
            # 推理
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            
            start_time.record()
            
            # 根据模型类型进行推理
            if model_type in ['basic', 'yolov11', 'rtdetr', 'nanodet']:
                predictions = model(images)
                # 检查输出是否为字典类型
                if isinstance(predictions, dict) and 'detections' in predictions:
                    predictions = predictions['detections']
            elif model_type == 'fasterrcnn':
                predictions = model(images)
                # 检查输出是否为字典类型
                if isinstance(predictions, dict) and 'detections' in predictions:
                    predictions = predictions['detections']
            elif model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
                # 创建元数据
                metadata = torch.zeros(images.shape[0], 32, device=device)
                
                # 根据模型类型调用前向传播
                if model_type in ['embodied_iiet', 'embodied_eart']:
                    output_dict = model(images, metadata, training=False)
                else:
                    output_dict = model(images, metadata)
                
                # 获取检测结果
                predictions = output_dict['detections']
                
                # 如果需要生成热力图
                if generate_heatmaps and batch_idx % 5 == 0:  # 每5个批次生成一次热力图
                    # 获取原始图像（如果存在）
                    original_images = batch.get('original_image', None)
                    
                    # 获取文件名（如果存在）
                    filenames = None
                    if 'path' in batch:
                        filenames = [os.path.basename(p) for p in batch['path']]
                    
                    # 生成热力图
                    generate_and_save_heatmaps(
                        images,
                        output_dict,
                        original_images,
                        batch_idx,
                        model_type,
                        heatmap_dir,
                        prefix=f"batch_{batch_idx}",
                        filenames=filenames
                    )
            else:
                raise ValueError(f"不支持的模型类型: {model_type}")
            
            end_time.record()
            torch.cuda.synchronize()
            inference_time = start_time.elapsed_time(end_time)
            inference_times.append(inference_time)
            
            # 保存预测和目标
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            
            # 可视化部分样本
            if batch_idx % 5 == 0:  # 每5个批次保存一次可视化
                for i in range(min(2, len(images))):  # 每批次最多保存2张图像
                    img_tensor = images[i].cpu()
                    pred_boxes = predictions[i].cpu()
                    target_boxes = targets[i].cpu()
                    
                    # 保存可视化
                    vis_path = os.path.join(vis_dir, f'batch_{batch_idx}_img_{i}.png')
                    visualize_predictions(
                        img_tensor, 
                        pred_boxes, 
                        target_boxes, 
                        vis_path, 
                        confidence_threshold
                    )
    
    # 合并所有批次的数据
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # 计算评估指标
    metrics = compute_detection_metrics(
        all_predictions, 
        all_targets, 
        iou_threshold=iou_threshold,
        conf_threshold=confidence_threshold
    )
    
    # 添加推理速度指标
    avg_inference_time = np.mean(inference_times)
    metrics['avg_inference_time_ms'] = avg_inference_time
    
    # 打印主要指标
    logger.info(f"平均精度 (mAP@{iou_threshold}): {metrics['mAP']:.4f}")
    logger.info(f"精度 (Precision): {metrics['precision']:.4f}")
    logger.info(f"召回率 (Recall): {metrics['recall']:.4f}")
    logger.info(f"F1分数: {metrics['f1_score']:.4f}")
    logger.info(f"平均推理时间: {avg_inference_time:.2f} ms")
    
    return metrics

def generate_comparison_report(evaluation_results, output_dir):
    """生成模型比较报告"""
    logger = logging.getLogger(__name__)
    logger.info("正在生成模型比较报告...")
    
    # 准备数据
    model_names = []
    ap_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    inference_times = []
    
    for model_name, result in evaluation_results.items():
        metrics = result['metrics']
        model_names.append(model_name)
        ap_scores.append(metrics['mAP'])
        precision_scores.append(metrics['precision'])
        recall_scores.append(metrics['recall'])
        f1_scores.append(metrics['f1_score'])
        inference_times.append(metrics.get('avg_inference_time_ms', 0))
    
    # 创建对比表格
    comparison_table = {
        "模型": model_names,
        "mAP": ap_scores,
        "Precision": precision_scores,
        "Recall": recall_scores,
        "F1 Score": f1_scores,
        "推理时间 (ms)": inference_times
    }
    
    # 保存为CSV
    import pandas as pd
    df = pd.DataFrame(comparison_table)
    csv_path = os.path.join(output_dir, 'model_comparison.csv')
    df.to_csv(csv_path, index=False)
    
    # 绘制对比图表
    plt.figure(figsize=(12, 8))
    
    # mAP对比
    plt.subplot(2, 2, 1)
    plt.bar(model_names, ap_scores, color='skyblue')
    plt.title('Average Precision (mAP)')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    
    # Precision/Recall对比
    plt.subplot(2, 2, 2)
    x = np.arange(len(model_names))
    width = 0.35
    plt.bar(x - width/2, precision_scores, width, label='Precision', color='lightcoral')
    plt.bar(x + width/2, recall_scores, width, label='Recall', color='lightgreen')
    plt.title('Precision & Recall')
    plt.xticks(x, model_names, rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.legend()
    
    # F1 Score对比
    plt.subplot(2, 2, 3)
    plt.bar(model_names, f1_scores, color='lightsalmon')
    plt.title('F1 Score')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    
    # 推理时间对比
    plt.subplot(2, 2, 4)
    plt.bar(model_names, inference_times, color='lightseagreen')
    plt.title('Inference Time (ms)')
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(plot_path)
    
    logger.info(f"比较报告已保存到: {csv_path}")
    logger.info(f"比较图表已保存到: {plot_path}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='评估多个模型在测试集上的性能')
    parser.add_argument('--test_dir', type=str, default='/root/autodl-tmp/poppy/experiment/test',
                        help='测试数据目录')
    parser.add_argument('--results_dir', type=str, default='/root/autodl-tmp/poppy/experiment/results',
                        help='包含模型检查点的结果目录')
    parser.add_argument('--output_dir', type=str, default='/root/autodl-tmp/poppy/experiment/evaluation_results',
                        help='评估结果输出目录')
    parser.add_argument('--generate_heatmaps', action='store_true',
                        help='是否生成热力图可视化')
    parser.add_argument('--iou_threshold', type=float, default=0.1,
                        help='IoU阈值')
    parser.add_argument('--confidence_threshold', type=float, default=0.3,
                        help='置信度阈值')
    parser.add_argument('--img_size', type=int, default=384,
                        help='输入图像大小')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    seed_everything(args.seed)
    
    # 评估模型
    evaluate_models(
        test_dir=args.test_dir,
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        generate_heatmaps=args.generate_heatmaps,
        iou_threshold=args.iou_threshold,
        confidence_threshold=args.confidence_threshold,
        img_size=args.img_size,
        batch_size=args.batch_size
    )

if __name__ == "__main__":
    main() 