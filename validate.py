import logging
import os
import time
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from utils import (
    seed_everything, save_checkpoint, load_checkpoint, 
    evaluate_model, visualize_predictions, setup_logger,
    DetectionLoss
)
from heatmaps import generate_and_save_heatmaps

def validate(model, val_loader, device, epoch, output_dir, model_type='basic', iou_threshold=0.1, confidence_threshold=0.3, generate_heatmap=False):
    """
    在验证集上评估模型
    
    参数:
        model: 待评估的模型
        val_loader: 验证数据加载器
        device: 使用的设备
        epoch: 当前轮次
        output_dir: 输出目录
        model_type: 模型类型
        iou_threshold: IOU阈值
        confidence_threshold: 置信度阈值
        generate_heatmap: 是否生成热力图
        
    返回:
        评估指标字典
    """
    # 获取logger
    logger = logging.getLogger(__name__)
    
    model.eval()
    all_gt_boxes = []
    all_pred_boxes = []
    inference_times = []
    
    # 如果生成热力图，创建保存目录
    if generate_heatmap:
        heatmap_dir = os.path.join(output_dir, f'heatmaps_epoch_{epoch}')
        os.makedirs(heatmap_dir, exist_ok=True)
        logger.info(f"热力图将保存至: {heatmap_dir}")
    
    # 记录消融实验信息
    ablation_info = {}
    if model_type == 'embodied_iiet' and hasattr(model, 'use_pim'):
        ablation_info['use_pim'] = model.use_pim
        ablation_info['use_smmm'] = model.use_smmm
        ablation_info['use_crm'] = model.use_crm
    elif model_type == 'embodied_eart' and hasattr(model, 'use_pim'):
        ablation_info['use_pim'] = model.use_pim
        ablation_info['use_smmm'] = model.use_smmm if hasattr(model, 'use_smmm') else model.base_iiet.use_smmm
        ablation_info['use_crm'] = model.use_crm if hasattr(model, 'use_crm') else model.base_iiet.use_crm
        ablation_info['use_mcg'] = model.use_mcg if hasattr(model, 'use_mcg') else False
        ablation_info['use_esa'] = model.use_esa if hasattr(model, 'use_esa') else False
        if hasattr(model, 'coherence_factor'):
            ablation_info['coherence_factor'] = model.coherence_factor
    
    # 打印实际使用的模块状态和参数数量
    active_params = 0
    inactive_params = 0
    
    # 标记不应计算的参数前缀
    skip_prefixes = []
    
    # 根据模型类型和使用的模块判断哪些参数前缀应该被跳过
    if model_type == 'embodied_iiet':
        if hasattr(model, 'use_pim') and not model.use_pim:
            skip_prefixes.extend(['identity_representation', 'identity_embedding', 'perspective_transform', 'uncertainty_gate'])
        if hasattr(model, 'use_smmm') and not model.use_smmm:
            skip_prefixes.append('bcu_network')
        if hasattr(model, 'use_crm') and not model.use_crm:
            skip_prefixes.extend(['vae_encoder', 'vae_decoder', 'uncertainty_heads', 'cf_discriminator'])
    elif model_type == 'embodied_eart': 
        # EmbodiedEART和EmbodiedEART都可能有这个属性
        if hasattr(model, 'use_pim') and not model.use_pim:
            skip_prefixes.extend(['identity_coherence', 'coherence_gate'])
        if hasattr(model, 'use_mcg') and not model.use_mcg:
            skip_prefixes.extend(['metacognitive_layer', 'identity_conflict_detector', 'task_preservation'])
        if hasattr(model, 'use_esa') and not model.use_esa:
            skip_prefixes.extend(['environment_feature_extractor', 'terrain_analyzer', 
                               'concealment_analyzer', 'accessibility_analyzer', 
                               'suitability_fusion', 'region_proposal'])
        # 检查base_iiet中的模块
        if hasattr(model, 'base_iiet'):
            if hasattr(model.base_iiet, 'use_pim') and not model.base_iiet.use_pim:
                skip_prefixes.extend(['base_iiet.identity_representation', 'base_iiet.identity_embedding', 
                                  'base_iiet.perspective_transform', 'base_iiet.uncertainty_gate'])
            if hasattr(model.base_iiet, 'use_smmm') and not model.base_iiet.use_smmm:
                skip_prefixes.append('base_iiet.bcu_network')
            if hasattr(model.base_iiet, 'use_crm') and not model.base_iiet.use_crm:
                skip_prefixes.extend(['base_iiet.vae_encoder', 'base_iiet.vae_decoder', 
                                   'base_iiet.uncertainty_heads', 'base_iiet.cf_discriminator'])
    
    # 计算实际使用的参数数量
    for name, parameter in model.named_parameters():
        param_count = parameter.numel()
        is_inactive = any(prefix in name for prefix in skip_prefixes)
        if is_inactive:
            inactive_params += param_count
        else:
            active_params += param_count
    
    # 打印实际使用的模块状态和参数数量
    if ablation_info:
        logger.info(f"消融实验配置: {ablation_info}")
        logger.info(f"有效模型参数: {active_params:,} ({active_params/1e6:.2f}M)")
        logger.info(f"未使用的参数: {inactive_params:,} ({inactive_params/1e6:.2f}M)")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            targets = batch['boxes'].to(device)
            
            # 记录推理时间
            start_time = time.time()
            
            # 根据模型类型进行推理
            if model_type in ['basic', 'yolov11', 'rtdetr', 'nanodet', 'yolov7']:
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
                    output_dict = model(images, metadata, targets=targets, training=False)
                else:
                    output_dict = model(images, metadata)
                
                # 获取检测结果
                predictions = output_dict['detections']
                
                # 为IIET模型创建所需的热力图特征（如果它们不存在的话）
                if model_type == 'embodied_iiet':
                    # 添加注意力特征（如果不存在）
                    if ('attention_weights' not in output_dict or output_dict['attention_weights'] is None) and \
                        ('hard_attention' not in output_dict or output_dict['hard_attention'] is None):
                        # 尝试生成注意力热力图
                        
                        # 方法1：如果模型有attention属性，尝试提取注意力权重
                        try:
                            if hasattr(model, 'last_attention_weights') and model.last_attention_weights is not None:
                                output_dict['attention_weights'] = model.last_attention_weights
                            # 或者提取特定模块的注意力
                            elif hasattr(model, 'transformer') and hasattr(model.transformer, 'last_attn_weights'):
                                output_dict['attention_weights'] = model.transformer.last_attn_weights
                        except Exception as e:
                            logger.info(f"从模型属性提取注意力权重失败: {str(e)}")
                        
                        # 方法2：如果有不确定性图，通过转换创建注意力图
                        if 'uncertainty' in output_dict and output_dict['uncertainty'] is not None:
                            # 从不确定性的反面创建注意力图（简单近似）
                            try:
                                uncertainty = output_dict['uncertainty']
                                # 归一化到0-1范围
                                min_val = uncertainty.min()
                                max_val = uncertainty.max()
                                if max_val > min_val:
                                    norm_uncertainty = (uncertainty - min_val) / (max_val - min_val)
                                else:
                                    norm_uncertainty = uncertainty * 0
                                
                                # 反转并用作注意力 (1 - 不确定性)
                                attention = 1.0 - norm_uncertainty
                                output_dict['synthetic_attention'] = attention
                            except Exception as e:
                                logger.info(f"从不确定性创建注意力图失败: {str(e)}")
                    
                    # 添加记忆特征（如果不存在）
                    if 'memory_state' not in output_dict or output_dict['memory_state'] is None:
                        # 尝试生成记忆状态可视化
                        try:
                            # 方法1：如果模型有memory属性，尝试提取记忆状态
                            if hasattr(model, 'memory') and model.memory is not None:
                                output_dict['memory_state'] = model.memory
                            # 或者提取特定模块的记忆状态
                            elif hasattr(model, 'memory_module') and hasattr(model.memory_module, 'state'):
                                output_dict['memory_state'] = model.memory_module.state
                        except Exception as e:
                            logger.info(f"从模型属性提取记忆状态失败: {str(e)}")
                        
                        # 方法2：创建一个合成的记忆状态（用于演示）
                        if 'memory_state' not in output_dict or output_dict['memory_state'] is None:
                            try:
                                # 创建一个基于批次索引和图像数据的简单记忆状态
                                # 这只是一个演示，显示记忆可视化的效果
                                batch_size = images.shape[0]
                                # 创建一个简单的合成记忆状态（16x16的特征图）
                                memory_state = torch.zeros((batch_size, 16, 16), device=device)
                                
                                # 基于图像数据填充一些模式
                                for b in range(batch_size):
                                    # 简单地从图像数据生成一些模式
                                    img_data = images[b].mean(dim=0)  # 平均所有通道
                                    # 下采样到16x16
                                    h, w = img_data.shape
                                    stride_h, stride_w = h // 16, w // 16
                                    for i in range(16):
                                        for j in range(16):
                                            memory_state[b, i, j] = img_data[i * stride_h, j * stride_w]
                                
                                output_dict['synthetic_memory'] = memory_state
                            except Exception as e:
                                logger.info(f"创建合成记忆状态失败: {str(e)}")
                
                # 如果需要生成热力图
                if generate_heatmap:
                    original_images = batch['original_image'] if 'original_image' in batch else None
                    
                    # 获取图像文件名（如果存在）
                    filenames = None
                    if 'filename' in batch:
                        filenames = batch['filename']
                    elif 'filenames' in batch:
                        filenames = batch['filenames']
                    elif 'image_path' in batch:
                        filenames = batch['image_path']
                    elif 'image_paths' in batch:
                        filenames = batch['image_paths']
                    
                    # 生成和保存热力图
                    generate_and_save_heatmaps(
                        images, 
                        output_dict, 
                        original_images,
                        batch_idx, 
                        model_type, 
                        heatmap_dir,
                        prefix="batch",
                        filenames=filenames
                    )
            else:
                raise ValueError(f"不支持的模型类型: {model_type}")
            
            # 记录推理时间
            end_time = time.time()
            inference_time = (end_time - start_time) * 1000  # 毫秒
            inference_times.append(inference_time)
            
            # 处理预测结果
            if isinstance(predictions, dict) and 'detections' in predictions:
                predictions = predictions['detections']
            
            # 确保predictions是在CPU上
            if isinstance(predictions, torch.Tensor):
                predictions = predictions.detach().cpu()
            
            # 获取有效预测框 (置信度 > iou_threshold)
            for i in range(len(images)):
                valid_preds = []
                for box in predictions[i]:
                    # 如果box是张量且在GPU上，则移动到CPU
                    if isinstance(box, torch.Tensor) and box.device.type == 'cuda':
                        box = box.detach().cpu()
                    
                    # 只保留置信度大于阈值的预测框
                    if box[4] > confidence_threshold:
                        # 转换为[x1, y1, x2, y2, conf]格式
                        x, y, w, h, conf = box
                        x1 = (x - w/2)
                        y1 = (y - h/2)
                        x2 = (x + w/2)
                        y2 = (y + h/2)
                        valid_preds.append([x1, y1, x2, y2, conf])
                
                # 获取对应的真实框
                valid_targets = []
                for box in targets[i]:
                    # 如果box是张量且在GPU上，则移动到CPU
                    if isinstance(box, torch.Tensor) and box.device.type == 'cuda':
                        box = box.detach().cpu()
                    
                    # 只处理有效真实框 (置信度 > 0)
                    if box[4] > 0:
                        # 转换为[x1, y1, x2, y2, conf]格式
                        x, y, w, h, conf = box
                        x1 = (x - w/2)
                        y1 = (y - h/2)
                        x2 = (x + w/2)
                        y2 = (y + h/2)
                        valid_targets.append([x1, y1, x2, y2, conf])
                
                all_pred_boxes.append(valid_preds)
                all_gt_boxes.append(valid_targets)
    
    # 将预测框和目标框列表转换为NumPy数组，以便evaluate_model正确处理
    # 添加这段代码来解决TypeError: list indices must be integers or slices, not tuple错误
    converted_pred_boxes = []
    converted_gt_boxes = []
    
    for pred_boxes, gt_boxes in zip(all_pred_boxes, all_gt_boxes):
        # 如果列表为空，创建一个空的NumPy数组，否则转换列表为NumPy数组
        if len(pred_boxes) > 0:
            # 检查是否为CUDA张量，如果是先移动到CPU
            if isinstance(pred_boxes, torch.Tensor):
                pred_boxes = pred_boxes.detach().cpu()
            converted_pred_boxes.append(np.array(pred_boxes))
        else:
            converted_pred_boxes.append(np.zeros((0, 5)))
            
        if len(gt_boxes) > 0:
            # 检查是否为CUDA张量，如果是先移动到CPU
            if isinstance(gt_boxes, torch.Tensor):
                gt_boxes = gt_boxes.detach().cpu()
            converted_gt_boxes.append(np.array(gt_boxes))
        else:
            converted_gt_boxes.append(np.zeros((0, 5)))
    
    # 计算评估指标
    metrics = evaluate_model(converted_pred_boxes, converted_gt_boxes, iou_threshold=iou_threshold)
    metrics['inference_time'] = sum(inference_times) / len(inference_times)
    
    # 可视化验证结果
    # vis_dir = os.path.join(output_dir, 'val_visualizations')
    # os.makedirs(vis_dir, exist_ok=True)
    
    # 可视化所有图像，不限制数量
    vis_batch = next(iter(val_loader))
    vis_images = vis_batch['image'].to(device)  # 不再限制只取前4张
    
    # 根据模型类型进行推理
    with torch.no_grad():
        if model_type in ['basic', 'yolov11', 'rtdetr', 'nanodet', 'yolov7']:
            vis_preds = model(vis_images)
            # 检查输出是否为字典类型
            if isinstance(vis_preds, dict) and 'detections' in vis_preds:
                vis_preds = vis_preds['detections']
        elif model_type == 'fasterrcnn':
            vis_preds = model(vis_images)
            # 检查输出是否为字典类型
            if isinstance(vis_preds, dict) and 'detections' in vis_preds:
                vis_preds = vis_preds['detections']
        elif model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
            # 创建元数据
            metadata = torch.zeros(vis_images.shape[0], 32, device=device)
            
            # 根据模型类型调用前向传播
            if model_type in ['embodied_iiet', 'embodied_eart']:
                output_dict = model(vis_images, metadata, targets=targets, training=False)
            else:
                output_dict = model(vis_images, metadata)
            
            # 获取检测结果
            vis_preds = output_dict['detections']
            
            # 如果需要生成热力图，为可视化样本创建热力图
            if generate_heatmap:
                original_images = vis_batch['original_image'] if 'original_image' in vis_batch else None
                
                # 获取图像文件名（如果存在）
                filenames = None
                if 'filename' in vis_batch:
                    filenames = vis_batch['filename']
                elif 'filenames' in vis_batch:
                    filenames = vis_batch['filenames']
                elif 'image_path' in vis_batch:
                    filenames = vis_batch['image_path']
                elif 'image_paths' in vis_batch:
                    filenames = vis_batch['image_paths']
                
                # 生成热力图并保存
                generate_and_save_heatmaps(
                    vis_images, 
                    output_dict, 
                    original_images, 
                    9999,  # 特殊批次ID用于可视化样本
                    model_type, 
                    heatmap_dir,
                    prefix="vis_sample",
                    filenames=filenames
                )
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 处理预测结果
        if isinstance(vis_preds, dict) and 'detections' in vis_preds:
            vis_preds = vis_preds['detections']
    
    return metrics
