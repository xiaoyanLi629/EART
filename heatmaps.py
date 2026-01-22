import os
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import logging

def generate_and_save_heatmaps(images, output_dict, original_images, batch_idx, model_type, save_dir, prefix="batch", filenames=None):
    """
    生成并保存模型的热力图
    
    参数:
        images: 输入图像张量 [B, C, H, W]
        output_dict: 模型输出字典
        original_images: 原始未处理图像，用于热力图叠加（如果有）
        batch_idx: 批次索引
        model_type: 模型类型
        save_dir: 保存目录
        prefix: 文件名前缀
        filenames: 输入图像的文件名（可选）
    """
    # 确保输出目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 输出调试信息，查看模型输出字典中包含哪些键
    logger = logging.getLogger(__name__)
    logger.info(f"模型类型 {model_type} 的输出字典包含以下键：{list(output_dict.keys())}")
    
    # 如果是特定模型类型，详细记录其输出
    if model_type in ['embodied_iiet', 'embodied_eart']:
        logger.info(f"模型 {model_type} 详细输出结构:")
        for key, value in output_dict.items():
            if isinstance(value, torch.Tensor):
                logger.info(f"  - {key}: Tensor 形状 {value.shape}")
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], torch.Tensor):
                logger.info(f"  - {key}: List of Tensors, 第一个元素形状 {value[0].shape}, 长度 {len(value)}")
            elif isinstance(value, dict):
                logger.info(f"  - {key}: Dict 包含键 {list(value.keys())}")
            else:
                logger.info(f"  - {key}: {type(value)}")
    
    # 处理批次中的所有图像
    max_images = images.size(0)
    
    # 为每种类型的热力图创建子目录，仅保留需要的目录
    uncertainty_dir = os.path.join(save_dir, 'uncertainty')
    attention_dir = os.path.join(save_dir, 'attention')
    memory_dir = os.path.join(save_dir, 'memory')
    os.makedirs(uncertainty_dir, exist_ok=True)
    os.makedirs(attention_dir, exist_ok=True)
    os.makedirs(memory_dir, exist_ok=True)
    
    # 获取输入文件名（如果可用）
    if filenames is not None:
        # 使用传入的文件名
        if isinstance(filenames, list) or isinstance(filenames, tuple):
            file_list = filenames
        else:
            file_list = [filenames] * max_images
    elif hasattr(images, 'filenames'):
        file_list = images.filenames
    elif hasattr(images, 'filename'):
        file_list = [images.filename] * max_images
    else:
        # 如果没有文件名属性，使用默认命名
        file_list = [f"image_{batch_idx}_{i}" for i in range(max_images)]
    
    # 处理每张图像
    for i in range(max_images):
        # 获取文件名（如果可用，否则使用默认命名）
        if i < len(file_list) and file_list[i]:
            # 提取文件名（不含路径和扩展名）
            if isinstance(file_list[i], str):
                filename = os.path.splitext(os.path.basename(file_list[i]))[0]
            else:
                filename = f"{prefix}_{batch_idx}_img_{i}"
        else:
            filename = f"{prefix}_{batch_idx}_img_{i}"
        
        # 准备原始图像用于叠加热力图
        if original_images is not None:
            # 如果有原始图像，使用它
            orig_img = original_images[i].numpy()
        else:
            # 否则使用模型输入，转换回普通图像格式
            img = images[i].detach().cpu().numpy()
            # 从CHW转为HWC
            img = np.transpose(img, (1, 2, 0))
            # 从归一化恢复
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            orig_img = (img * std + mean) * 255
            orig_img = orig_img.astype(np.uint8)
        
        # 检查EmbodiedEART模型的热图字典，只提取关注的热图类型
        if 'heatmaps' in output_dict and isinstance(output_dict['heatmaps'], dict):
            heatmaps_dict = output_dict['heatmaps']
            logger.info(f"发现heatmaps字典，包含以下热图：{list(heatmaps_dict.keys())}")
            
            # 处理每种热图，跳过元认知和环境相关热图
            for heatmap_name, heatmap_tensor in heatmaps_dict.items():
                if heatmap_tensor is None:
                    continue
                
                # 跳过元认知和环境相关热图
                if ('metacognitive' in heatmap_name or 
                    'suitability' in heatmap_name or 
                    'terrain' in heatmap_name or 
                    'concealment' in heatmap_name or 
                    'accessibility' in heatmap_name or
                    'environmental' in heatmap_name):
                    continue
                
                # 只处理注意力和记忆相关热图
                if 'attention' in heatmap_name or 'memory' in heatmap_name:
                    try:
                        # 提取当前图像的热图
                        if isinstance(heatmap_tensor, torch.Tensor):
                            heatmap = heatmap_tensor[i].detach().cpu().numpy()
                        elif isinstance(heatmap_tensor, np.ndarray):
                            heatmap = heatmap_tensor[i]
                        else:
                            continue  # 跳过不支持的类型
                        
                        # 根据热图名称确定保存目录和可视化参数
                        if 'memory' in heatmap_name:
                            save_subdir = memory_dir
                            cmap = 'viridis'
                            alpha = 0.6
                            label = 'Memory'
                        else:  # attention相关
                            save_subdir = attention_dir
                            cmap = 'viridis'
                            alpha = 0.6
                            label = 'Attention'
                        
                        # 处理热图数据
                        if len(heatmap.shape) > 2:
                            # 如果是高维张量，转换为2D
                            if len(heatmap.shape) == 3:  # [C, H, W]
                                heatmap = heatmap.mean(axis=0)
                            elif len(heatmap.shape) == 4:  # [B, C, H, W]
                                heatmap = heatmap.mean(axis=(0, 1))
                            elif len(heatmap.shape) == 1:  # [D]
                                # 尝试将1D向量重塑为2D图
                                size = int(np.sqrt(heatmap.shape[0]))
                                heatmap = heatmap.reshape((size, -1))
                        
                        # 调整热图大小以匹配原始图像大小
                        h, w = orig_img.shape[:2]
                        heatmap_resized = cv2.resize(heatmap, (w, h))
                        
                        # 保存叠加的热力图
                        plt.figure(figsize=(10, 8))
                        plt.imshow(orig_img)
                        plt.imshow(heatmap_resized, cmap=cmap, alpha=alpha)
                        plt.colorbar(label=label)
                        plt.title(f'{heatmap_name} Overlay')
                        plt.savefig(os.path.join(save_subdir, f"{filename}_{heatmap_name}.png"))
                        plt.close()
                    except Exception as e:
                        logger.error(f"处理热图 {heatmap_name} 时出错: {e}")
        # 1. 处理不确定性热力图（如果存在）
        if 'uncertainty' in output_dict and output_dict['uncertainty'] is not None:
            try:
                uncertainty_map = output_dict['uncertainty'][i].detach().cpu().numpy()
                # 如果有多个通道，取平均
                if len(uncertainty_map.shape) > 2:
                    uncertainty_map = uncertainty_map.mean(axis=0)
                
                # 调整热力图大小以匹配原始图像大小
                h, w = orig_img.shape[:2]
                uncertainty_map_resized = cv2.resize(uncertainty_map, (w, h))
                
                # 只保存叠加的热力图
                plt.figure(figsize=(10, 8))
                plt.imshow(orig_img)
                plt.imshow(uncertainty_map_resized, cmap='viridis', alpha=0.5)
                plt.colorbar(label='Uncertainty')
                plt.title('Uncertainty Overlay')
                plt.savefig(os.path.join(uncertainty_dir, f"{filename}_uncertainty.png"))
                plt.close()
            except Exception as e:
                logger.error(f"处理不确定性热图时出错: {e}")
        
        # 2. 处理注意力热力图（如果存在）
        attention_maps = []
        
        # 对于EmbodiedAdvancedDetector模型，检查hard_attention
        if 'hard_attention' in output_dict and output_dict['hard_attention'] is not None:
            try:
                hard_attention = output_dict['hard_attention'][i].detach().cpu().numpy()
                # 如果有多个通道，取平均（如果需要）
                if len(hard_attention.shape) > 2:
                    hard_attention = hard_attention.mean(axis=0)
                
                attention_maps.append(('hard_attention', hard_attention))
            except Exception as e:
                logger.error(f"处理hard_attention时出错: {e}")
        
        # 检查合成注意力特征
        if 'synthetic_attention' in output_dict and output_dict['synthetic_attention'] is not None:
            try:
                synth_attention = output_dict['synthetic_attention'][i].detach().cpu().numpy()
                # 如果有多个通道，取平均
                if len(synth_attention.shape) > 2:
                    synth_attention = synth_attention.mean(axis=0)
                
                attention_maps.append(('synthetic_attention', synth_attention))
            except Exception as e:
                logger.error(f"处理synthetic_attention时出错: {e}")
        
        # 处理基础模型的注意力特征
        if model_type in ['embodied_adv', 'embodied_iiet', 'embodied_eart']:
            base_attn_keys = ['self_attention', 'cross_attention', 'attention_weights', 'attention_map']
            for key in base_attn_keys:
                if key in output_dict and output_dict[key] is not None:
                    try:
                        attn_map = output_dict[key][i].detach().cpu().numpy()
                        if len(attn_map.shape) > 2:
                            attn_map = attn_map.mean(axis=0)
                        attention_maps.append((key, attn_map))
                    except Exception as e:
                        logger.error(f"处理注意力特征 {key} 时出错: {e}")
        
        # 如果有其他类型的注意力图，也添加处理
        # 例如，处理强化注意力图（如果存在）
        if model_type in ['embodied_iiet', 'embodied_eart']:
            # 添加对IIET特有的注意力机制的支持
            # 检查是否存在其他可能的注意力相关特征
            attention_keys = [key for key in output_dict.keys() if 'attention' in key.lower() or 'attn' in key.lower()]
            for key in attention_keys:
                if key not in ['attention_weights', 'hard_attention', 'synthetic_attention', 'self_attention', 'cross_attention', 'attention_map'] and output_dict[key] is not None:
                    try:
                        attn_map = output_dict[key][i].detach().cpu().numpy()
                        # 如果是高维张量，取最后两个维度或平均化处理
                        if len(attn_map.shape) > 2:
                            # 对于注意力头，可能需要平均化
                            if len(attn_map.shape) == 3:  # [heads, h, w] 或类似形状
                                attn_map = attn_map.mean(axis=0)
                            elif len(attn_map.shape) == 4:  # [heads, channels, h, w] 或类似形状
                                attn_map = attn_map.mean(axis=(0, 1))
                        attention_maps.append((key, attn_map))
                    except Exception as e:
                        logger.error(f"处理注意力特征 {key} 时出错: {e}")
        
        # 处理所有收集的注意力图
        for name, attention_map in attention_maps:
            try:
                # 调整热力图大小以匹配原始图像大小
                h, w = orig_img.shape[:2]
                attention_map_resized = cv2.resize(attention_map, (w, h))
                
                # 只保存叠加的热力图
                plt.figure(figsize=(10, 8))
                plt.imshow(orig_img)
                plt.imshow(attention_map_resized, cmap='viridis', alpha=0.6)
                plt.colorbar(label='Attention')
                plt.title(f'{name} Overlay')
                plt.savefig(os.path.join(attention_dir, f"{filename}_{name}.png"))
                plt.close()
            except Exception as e:
                logger.error(f"处理注意力热图 {name} 时出错: {e}")
        
        # 3. 处理记忆相关热力图（如果存在）
        if 'memory_state' in output_dict and output_dict['memory_state'] is not None:
            # 记忆状态通常是一维向量，我们将其转换为2D热图进行可视化
            try:
                memory_state = output_dict['memory_state'][i].detach().cpu().numpy()
                
                # 如果记忆状态可以重构为2D图像，生成并叠加热力图
                if len(memory_state.shape) >= 2:
                    # 已经是2D或更高维
                    if len(memory_state.shape) > 2:
                        # 如果是高维，取平均到2D
                        while len(memory_state.shape) > 2:
                            memory_state = memory_state.mean(axis=0)
                    
                    # 调整热力图大小以匹配原始图像大小
                    h, w = orig_img.shape[:2]
                    memory_resized = cv2.resize(memory_state, (w, h))
                    
                    # 只保存叠加的热力图
                    plt.figure(figsize=(10, 8))
                    plt.imshow(orig_img)
                    plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
                    plt.colorbar(label='Memory Value')
                    plt.title('Memory State Overlay')
                    plt.savefig(os.path.join(memory_dir, f"{filename}_memory.png"))
                    plt.close()
                elif len(memory_state.shape) == 1:
                    # 对于1D记忆状态，尝试重构为2D热图
                    try:
                        # 尝试将记忆状态重构为最接近的正方形
                        side = int(np.sqrt(memory_state.size))
                        memory_reshaped = memory_state[:side*side].reshape(side, side)
                        
                        # 调整热力图大小以匹配原始图像大小
                        h, w = orig_img.shape[:2]
                        memory_resized = cv2.resize(memory_reshaped, (w, h))
                        
                        # 只保存叠加的热力图
                        plt.figure(figsize=(10, 8))
                        plt.imshow(orig_img)
                        plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
                        plt.colorbar(label='Memory Value')
                        plt.title('Memory State Overlay')
                        plt.savefig(os.path.join(memory_dir, f"{filename}_memory.png"))
                        plt.close()
                    except:
                        # 如果重构失败，不生成1D状态的柱状图
                        logger.info(f"跳过1D记忆状态的可视化: {memory_state.shape}")
            except Exception as e:
                logger.error(f"处理记忆状态时出错: {e}")
        
        # 检查合成记忆特征
        if 'synthetic_memory' in output_dict and output_dict['synthetic_memory'] is not None:
            try:
                synth_memory = output_dict['synthetic_memory'][i].detach().cpu().numpy()
                
                if len(synth_memory.shape) == 2:
                    # 调整热力图大小以匹配原始图像大小
                    h, w = orig_img.shape[:2]
                    memory_resized = cv2.resize(synth_memory, (w, h))
                    
                    # 只保存叠加的热力图
                    plt.figure(figsize=(10, 8))
                    plt.imshow(orig_img)
                    plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
                    plt.colorbar(label='Synthetic Memory')
                    plt.title('Synthetic Memory Overlay')
                    plt.savefig(os.path.join(memory_dir, f"{filename}_synthetic_memory.png"))
                    plt.close()
                elif len(synth_memory.shape) > 2:
                    # 如果是多维的，取平均到2D
                    while len(synth_memory.shape) > 2:
                        synth_memory = synth_memory.mean(axis=0)
                    
                    # 调整热力图大小以匹配原始图像大小
                    h, w = orig_img.shape[:2]
                    memory_resized = cv2.resize(synth_memory, (w, h))
                    
                    # 只保存叠加的热力图
                    plt.figure(figsize=(10, 8))
                    plt.imshow(orig_img)
                    plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
                    plt.colorbar(label='Synthetic Memory')
                    plt.title('Synthetic Memory Overlay')
                    plt.savefig(os.path.join(memory_dir, f"{filename}_synthetic_memory.png"))
                    plt.close()
            except Exception as e:
                logger.error(f"处理合成记忆特征时出错: {e}")