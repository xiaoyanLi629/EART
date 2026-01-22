import os
import argparse
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as transforms
import warnings
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 抑制警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Unexpected key\(s\) in state_dict.*")
warnings.filterwarnings("ignore", message=".*Missing key\(s\) in state_dict.*")
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # 禁用albumentations更新检查

# 导入自定义模块
from model import create_model
from utils import load_checkpoint, setup_logger

def parse_args():
    parser = argparse.ArgumentParser(description='无人机罂粟检测模型预测')
    parser.add_argument('--image_path', type=str, required=True, 
                        help='输入图像路径，可以是单张图像或目录')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='模型检查点路径')
    parser.add_argument('--output_dir', type=str, default='./results', 
                        help='输出目录')
    parser.add_argument('--model_size', type=str, default='tiny', 
                        choices=['tiny', 'small', 'base', 'large'],
                        help='模型大小')
    parser.add_argument('--model_type', type=str, default='basic',
                        choices=['basic', 'embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart', 'yolov11', 'fasterrcnn', 'rtdetr', 'nanodet'],
                        help='模型类型')
    parser.add_argument('--img_size', type=int, default=224, 
                        help='图像输入大小')
    parser.add_argument('--max_boxes', type=int, default=20, 
                        help='每张图像最大边界框数量')
    parser.add_argument('--conf_threshold', type=float, default=0.25, 
                        help='置信度阈值')
    parser.add_argument('--iou_threshold', type=float, default=0.45, 
                        help='IOU阈值，用于NMS')
    parser.add_argument('--generate_heatmap', action='store_true',
                        help='是否生成热力图（仅适用于支持的模型）')
    parser.add_argument('--use_memory', action='store_true',
                        help='是否使用记忆模块（仅适用于具身智能模型）')
    parser.add_argument('--use_active_perception', action='store_true',
                        help='是否使用主动感知模块（仅适用于具身智能模型）')
    
    args = parser.parse_args()
    return args

def preprocess_image(image_path, img_size):
    """预处理图像"""
    # 读取图像
    image = Image.open(image_path).convert('RGB')
    original_image = np.array(image)
    
    # 使用Albumentations进行预处理
    transform = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    
    transformed = transform(image=original_image)
    image_tensor = transformed['image']
    
    return image_tensor.unsqueeze(0), original_image

def process_predictions(predictions, conf_threshold=0.25, img_size=224):
    """处理模型预测结果，返回检测框"""
    # 提取置信度高于阈值的框
    if isinstance(predictions, dict) and 'detections' in predictions:
        predictions = predictions['detections']
    
    # 处理预测结果
    if isinstance(predictions, torch.Tensor):
        mask = predictions[..., 4] > conf_threshold
        filtered_predictions = predictions[mask]
    else:
        # 对于不同类型的模型输出进行适配
        filtered_predictions = []
        for pred in predictions:
            if pred[4] > conf_threshold:
                filtered_predictions.append(pred)
        filtered_predictions = torch.tensor(filtered_predictions)
    
    if len(filtered_predictions) == 0:
        return []
    
    # 转换相对坐标到绝对坐标
    boxes = []
    for pred in filtered_predictions:
        x, y, w, h, conf = pred.cpu().numpy()
        
        # 转换相对坐标到绝对像素坐标
        x1 = (x - w/2) * img_size
        y1 = (y - h/2) * img_size
        x2 = (x + w/2) * img_size
        y2 = (y + h/2) * img_size
        
        boxes.append([x1, y1, x2, y2, conf])
    
    return boxes

def predict_single_image(model, image_path, img_size, conf_threshold, device, model_type='basic', generate_heatmap=False, output_dir=None):
    """预测单张图像"""
    # 预处理图像
    image_tensor, original_image = preprocess_image(image_path, img_size)
    image_tensor = image_tensor.to(device)
    
    # 获取原始图像尺寸，用于后续坐标转换
    original_height, original_width = original_image.shape[:2]
    
    # 模型预测
    model.eval()
    with torch.no_grad():
        if model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
            # 具身智能模型需要元数据输入
            metadata = torch.zeros(1, 32, device=device)  # 模拟元数据
            output_dict = model(image_tensor, metadata)
            predictions = output_dict['detections'] if isinstance(output_dict, dict) else output_dict
            
            # 如果uncertainty值为None，创建一个合成的不确定性热力图
            if isinstance(output_dict, dict) and ('uncertainty' not in output_dict or output_dict['uncertainty'] is None):
                print("正在生成合成的不确定性热力图...")
                # 从边界框生成简单的不确定性热力图
                if 'detections' in output_dict and output_dict['detections'] is not None:
                    detections = output_dict['detections']
                    # 创建热力图，高度和宽度为输入图像的1/16
                    h, w = image_tensor.shape[2] // 16, image_tensor.shape[3] // 16
                    uncertainty_map = torch.zeros((1, 1, h, w), device=device)
                    
                    # 在每个检测框的位置附近创建高斯分布的不确定性
                    for box in detections[0]:
                        if len(box) >= 5 and box[4] > 0.3:  # 只处理置信度较高的框
                            cx, cy, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
                            for i in range(h):
                                for j in range(w):
                                    # 计算到中心的距离
                                    dist_x = (j - cx) ** 2
                                    dist_y = (i - cy) ** 2
                                    # 使用高斯函数创建不确定性
                                    uncertainty = torch.exp(-(dist_x + dist_y) / (2 * ((bw + bh) / 4) ** 2))
                                    uncertainty_map[0, 0, i, j] += uncertainty
                    
                    # 归一化
                    if uncertainty_map.max() > 0:
                        uncertainty_map = uncertainty_map / uncertainty_map.max()
                    
                    output_dict['uncertainty'] = uncertainty_map
                    print(f"已创建合成不确定性热力图，形状: {uncertainty_map.shape}")
            
            # 如果需要生成热力图
            if generate_heatmap and output_dir:
                # 创建热力图输出目录
                heatmap_dir = os.path.join(output_dir, 'heatmaps')
                os.makedirs(heatmap_dir, exist_ok=True)
                
                # 保存热力图
                generate_heatmaps(image_tensor, output_dict, original_image, image_path, heatmap_dir)
        else:
            output_dict = model(image_tensor)
            predictions = output_dict['detections'] if isinstance(output_dict, dict) else output_dict
    
    # 处理预测结果
    if model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
        boxes = process_predictions(predictions, conf_threshold, img_size)
    else:
        boxes = process_predictions(predictions[0], conf_threshold, img_size)
    
    # 将边界框坐标从模型输入尺寸转换到原始图像尺寸
    original_boxes = []
    for box in boxes:
        x1, y1, x2, y2, conf = box
        # 转换坐标比例
        x1_orig = x1 * (original_width / img_size)
        y1_orig = y1 * (original_height / img_size)
        x2_orig = x2 * (original_width / img_size)
        y2_orig = y2 * (original_height / img_size)
        original_boxes.append([x1_orig, y1_orig, x2_orig, y2_orig, conf])
    
    # 打印调试信息
    print(f"原始图像尺寸: {original_width}x{original_height}")
    if len(original_boxes) > 0:
        print(f"模型输入尺寸: {img_size}x{img_size}")
        print(f"转换前的边界框 (第一个): {boxes[0][:4]}")
        print(f"转换后的边界框 (第一个): {original_boxes[0][:4]}")
    
    return original_boxes, original_image

def generate_heatmaps(image_tensor, output_dict, original_image, image_path, save_dir):
    """
    生成并保存模型热力图
    
    参数:
        image_tensor: 输入图像张量
        output_dict: 模型输出字典
        original_image: 原始图像
        image_path: 原始图像路径（用于提取文件名）
        save_dir: 保存目录
    """
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # 输出调试信息
    print(f"模型输出字典包含以下键: {list(output_dict.keys())}")
    
    # 检查uncertainty的详细信息
    if 'uncertainty' in output_dict:
        if output_dict['uncertainty'] is None:
            print("uncertainty键存在但值为None")
        else:
            print(f"uncertainty值类型: {type(output_dict['uncertainty'])}")
            print(f"uncertainty值形状: {output_dict['uncertainty'].shape}")
            print(f"uncertainty值范围: {output_dict['uncertainty'].min().item()} - {output_dict['uncertainty'].max().item()}")
    else:
        print("uncertainty键不存在")
    
    # 为不同类型的热力图创建子目录
    uncertainty_dir = os.path.join(save_dir, 'uncertainty')
    attention_dir = os.path.join(save_dir, 'attention')
    memory_dir = os.path.join(save_dir, 'memory')
    os.makedirs(uncertainty_dir, exist_ok=True)
    os.makedirs(attention_dir, exist_ok=True)
    os.makedirs(memory_dir, exist_ok=True)
    
    # 1. 处理不确定性热力图（如果存在）
    if 'uncertainty' in output_dict and output_dict['uncertainty'] is not None:
        print(f"处理不确定性热力图，形状: {output_dict['uncertainty'].shape}")
        uncertainty_map = output_dict['uncertainty'][0].detach().cpu().numpy()
        # 如果有多个通道，取平均
        if len(uncertainty_map.shape) > 2:
            uncertainty_map = uncertainty_map.mean(axis=0)
        
        # 调整热力图大小以匹配原始图像大小
        h, w = original_image.shape[:2]
        uncertainty_map_resized = cv2.resize(uncertainty_map, (w, h))
        
        # 保存叠加的热力图
        plt.figure(figsize=(10, 8))
        plt.imshow(original_image)
        plt.imshow(uncertainty_map_resized, cmap='hot', alpha=0.5)
        plt.colorbar(label='Uncertainty')
        plt.title('Uncertainty Overlay')
        plt.savefig(os.path.join(uncertainty_dir, f'{image_name}_uncertainty.png'))
        plt.close()
    else:
        print(f"未找到不确定性热力图")
    
    # 2. 处理注意力热力图（如果存在）
    attention_maps = []
    
    # 对于EmbodiedAdvancedDetector模型，检查hard_attention
    if 'hard_attention' in output_dict and output_dict['hard_attention'] is not None:
        print(f"找到hard_attention热力图，形状: {output_dict['hard_attention'].shape}")
        hard_attention = output_dict['hard_attention'][0].detach().cpu().numpy()
        # 如果有多个通道，取平均
        if len(hard_attention.shape) > 2:
            hard_attention = hard_attention.mean(axis=0)
        
        attention_maps.append(('hard_attention', hard_attention))
    
    # 检查合成注意力特征
    if 'synthetic_attention' in output_dict and output_dict['synthetic_attention'] is not None:
        print(f"找到synthetic_attention热力图，形状: {output_dict['synthetic_attention'].shape}")
        synth_attention = output_dict['synthetic_attention'][0].detach().cpu().numpy()
        # 如果有多个通道，取平均
        if len(synth_attention.shape) > 2:
            synth_attention = synth_attention.mean(axis=0)
        
        attention_maps.append(('synthetic_attention', synth_attention))
    
    # 如果有其他类型的注意力图，也添加处理
    # 例如，处理注意力权重（如果存在）
    if 'attention_weights' in output_dict and output_dict['attention_weights'] is not None:
        print(f"找到attention_weights热力图，形状: {output_dict['attention_weights'].shape}")
        attn_weights = output_dict['attention_weights'][0].detach().cpu().numpy()
        attention_maps.append(('attention_weights', attn_weights))
    
    # 检查是否存在其他可能的注意力相关特征
    attention_keys = [key for key in output_dict.keys() if 'attention' in key.lower() or 'attn' in key.lower()]
    for key in attention_keys:
        if key not in ['hard_attention', 'synthetic_attention', 'attention_weights'] and output_dict[key] is not None:
            try:
                print(f"找到其他注意力热力图: {key}，形状: {output_dict[key].shape}")
                attn_map = output_dict[key][0].detach().cpu().numpy()
                # 如果是高维张量，取最后两个维度或平均化处理
                if len(attn_map.shape) > 2:
                    # 对于注意力头，可能需要平均化
                    if len(attn_map.shape) == 3:  # [heads, h, w] 或类似形状
                        attn_map = attn_map.mean(axis=0)
                    elif len(attn_map.shape) == 4:  # [heads, channels, h, w] 或类似形状
                        attn_map = attn_map.mean(axis=(0, 1))
                attention_maps.append((key, attn_map))
            except Exception as e:
                print(f"处理注意力特征 {key} 时出错: {str(e)}")
    
    # 如果未找到注意力特征，尝试从不确定性生成合成的注意力图
    if len(attention_maps) == 0 and 'uncertainty' in output_dict and output_dict['uncertainty'] is not None:
        try:
            print("未找到原生注意力热力图，尝试从不确定性生成合成注意力图")
            uncertainty = output_dict['uncertainty'][0].detach().cpu().numpy()
            # 如果有多个通道，取平均
            if len(uncertainty.shape) > 2:
                uncertainty = uncertainty.mean(axis=0)
            # 归一化到0-1范围
            min_val = np.min(uncertainty)
            max_val = np.max(uncertainty)
            if max_val > min_val:
                norm_uncertainty = (uncertainty - min_val) / (max_val - min_val)
            else:
                norm_uncertainty = uncertainty * 0
            # 反转作为注意力 (1 - 不确定性)
            synth_attention = 1.0 - norm_uncertainty
            attention_maps.append(('synthetic_attention', synth_attention))
        except Exception as e:
            print(f"从不确定性生成合成注意力图时出错: {str(e)}")
    
    # 处理所有收集的注意力图
    for name, attention_map in attention_maps:
        # 调整热力图大小以匹配原始图像大小
        h, w = original_image.shape[:2]
        attention_map_resized = cv2.resize(attention_map, (w, h))
        
        # 保存叠加的热力图
        plt.figure(figsize=(10, 8))
        plt.imshow(original_image)
        plt.imshow(attention_map_resized, cmap='jet', alpha=0.6)
        plt.colorbar(label='Attention')
        plt.title(f'{name} Overlay')
        plt.savefig(os.path.join(attention_dir, f'{image_name}_{name}.png'))
        plt.close()
    
    # 3. 处理记忆相关热力图（如果存在）
    if 'memory_state' in output_dict and output_dict['memory_state'] is not None:
        print(f"找到memory_state热力图，形状: {output_dict['memory_state'].shape}")
        # 记忆状态通常是一维向量，我们将其转换为2D热图进行可视化
        memory_state = output_dict['memory_state'][0].detach().cpu().numpy()
        
        # 如果记忆状态可以重构为2D图像，生成并叠加热力图
        if len(memory_state.shape) >= 2:
            # 已经是2D或更高维
            if len(memory_state.shape) > 2:
                # 如果是高维，取平均到2D
                while len(memory_state.shape) > 2:
                    memory_state = memory_state.mean(axis=0)
            
            # 调整热力图大小以匹配原始图像大小
            h, w = original_image.shape[:2]
            memory_resized = cv2.resize(memory_state, (w, h))
            
            # 保存叠加的热力图
            plt.figure(figsize=(10, 8))
            plt.imshow(original_image)
            plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
            plt.colorbar(label='Memory Value')
            plt.title('Memory State Overlay')
            plt.savefig(os.path.join(memory_dir, f'{image_name}_memory.png'))
            plt.close()
        elif len(memory_state.shape) == 1:
            # 对于1D记忆状态，尝试重构为2D热图
            try:
                # 尝试将记忆状态重构为最接近的正方形
                side = int(np.sqrt(memory_state.size))
                memory_reshaped = memory_state.reshape(side, -1)
                
                # 调整热力图大小以匹配原始图像大小
                h, w = original_image.shape[:2]
                memory_resized = cv2.resize(memory_reshaped, (w, h))
                
                # 保存叠加的热力图
                plt.figure(figsize=(10, 8))
                plt.imshow(original_image)
                plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
                plt.colorbar(label='Memory Value')
                plt.title('Memory State Overlay')
                plt.savefig(os.path.join(memory_dir, f'{image_name}_memory.png'))
                plt.close()
            except Exception as e:
                print(f"重构1D记忆状态时出错: {str(e)}")
                # 如果重构失败，保存原始1D状态的可视化
                plt.figure(figsize=(12, 6))
                plt.bar(range(len(memory_state)), memory_state)
                plt.title('Memory State Values')
                plt.xlabel('Memory Index')
                plt.ylabel('Value')
                plt.savefig(os.path.join(memory_dir, f'{image_name}_memory_1d.png'))
                plt.close()
    else:
        print(f"未找到记忆状态热力图")
    
    # 检查合成记忆特征
    if 'synthetic_memory' in output_dict and output_dict['synthetic_memory'] is not None:
        print(f"找到synthetic_memory热力图，形状: {output_dict['synthetic_memory'].shape}")
        synth_memory = output_dict['synthetic_memory'][0].detach().cpu().numpy()
        
        if len(synth_memory.shape) == 2:
            # 调整热力图大小以匹配原始图像大小
            h, w = original_image.shape[:2]
            memory_resized = cv2.resize(synth_memory, (w, h))
            
            # 保存叠加的热力图
            plt.figure(figsize=(10, 8))
            plt.imshow(original_image)
            plt.imshow(memory_resized, cmap='viridis', alpha=0.6)
            plt.colorbar(label='Memory Value')
            plt.title('Synthetic Memory Overlay')
            plt.savefig(os.path.join(memory_dir, f'{image_name}_synthetic_memory.png'))
            plt.close()
    
    print(f"热力图已保存到目录: {save_dir}")
    print(f"  - 不确定性热力图: {uncertainty_dir}")
    print(f"  - 注意力热力图: {attention_dir}")
    print(f"  - 记忆热力图: {memory_dir}")

def visualize_results(image, boxes, output_path):
    """可视化检测结果并保存"""
    # 使用PIL来处理图像，以保持原始分辨率
    if isinstance(image, np.ndarray):
        image_pil = Image.fromarray(image.astype('uint8'))
    else:
        image_pil = image
    
    # 获取图像尺寸
    img_width, img_height = image_pil.size
    print(f"可视化图像尺寸: {img_width}x{img_height}")
    
    # 创建绘图对象
    draw = ImageDraw.Draw(image_pil)
    
    # 尝试加载字体，如果失败则使用默认字体
    try:
        # 使用系统默认sans-serif字体，字体大小根据图像尺寸调整
        font_size = max(12, min(30, int(img_height / 40)))  # 基于图像高度的动态字体大小
        try:
            font = ImageFont.truetype("Arial.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", font_size)
            except:
                font = ImageFont.load_default()
    except IOError:
        font = ImageFont.load_default()
    
    # 计算线宽，根据图像尺寸调整
    line_width = max(1, min(5, int(img_height / 500)))  # 基于图像高度的动态线宽
    
    # 画出检测框
    for box in boxes:
        x1, y1, x2, y2, conf = box
        # 确保坐标为整数并在图像范围内
        x1 = max(0, min(int(x1), img_width - 1))
        y1 = max(0, min(int(y1), img_height - 1))
        x2 = max(0, min(int(x2), img_width - 1))
        y2 = max(0, min(int(y2), img_height - 1))
        
        # 绘制矩形框
        draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=line_width)
        
        # 绘制置信度文本
        conf_text = f"{conf:.2f}"
        text_bbox = draw.textbbox((x1, y1-font_size-5), conf_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # 确保文本背景框不超出图像边界
        text_y = max(0, y1-text_height-5)
        
        # 画文本背景
        draw.rectangle([(x1, text_y), (x1+text_width, text_y+text_height)], fill="red")
        # 画文本
        draw.text((x1, text_y), conf_text, fill="white", font=font)
    
    # 打印边界框信息
    if len(boxes) > 0:
        print(f"绘制的边界框数量: {len(boxes)}")
        print(f"第一个边界框 (调整后): [{int(boxes[0][0])}, {int(boxes[0][1])}, {int(boxes[0][2])}, {int(boxes[0][3])}]")
    
    # 保存结果图像，保持原始分辨率
    image_pil.save(output_path, quality=100)  # 使用最高质量保存

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 设置输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(os.path.join(args.output_dir, 'predict.log'))
    logger.info(f"参数: {args}")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 创建模型
    model_kwargs = {
        'use_memory': args.use_memory,
        'use_active_perception': args.use_active_perception
    }
    
    model = create_model(
        model_type=args.model_type,
        model_size=args.model_size,
        img_size=args.img_size,
        max_detections=args.max_boxes,
        pretrained=False,  # 不使用预训练权重，因为将加载我们训练好的权重
        **model_kwargs
    )
    
    # 加载模型权重
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # 处理不同格式的检查点
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model']) 
    else:
        # 尝试直接加载
        try:
            model.load_state_dict(checkpoint)
        except:
            logger.error("无法加载模型检查点！请检查模型类型和检查点格式。")
            return
    
    model = model.to(device)
    logger.info(f"模型加载成功: {args.model_path}")
    
    # 确定是单个图像还是目录
    if os.path.isdir(args.image_path):
        # 处理目录下的所有图像
        image_files = [os.path.join(args.image_path, f) for f in os.listdir(args.image_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))]
        logger.info(f"发现 {len(image_files)} 张图像，开始处理...")
        
        # 创建结果目录
        results_dir = os.path.join(args.output_dir, 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        # 处理每张图像
        for i, image_file in enumerate(image_files):
            try:
                logger.info(f"处理图像 {i+1}/{len(image_files)}: {image_file}")
                
                # 预测
                boxes, original_image = predict_single_image(
                    model, image_file, args.img_size, args.conf_threshold, device, 
                    args.model_type, args.generate_heatmap, args.output_dir
                )
                
                # 可视化结果
                image_name = os.path.splitext(os.path.basename(image_file))[0]
                output_path = os.path.join(results_dir, f"{image_name}_result.jpg")
                visualize_results(original_image, boxes, output_path)
                logger.info(f"结果已保存: {output_path}")
                
                # 打印检测结果
                logger.info(f"检测到 {len(boxes)} 个目标")
                for j, (x1, y1, x2, y2, conf) in enumerate(boxes):
                    logger.info(f"  边界框 {j+1}: [x1={int(x1)}, y1={int(y1)}, x2={int(x2)}, y2={int(y2)}], 置信度={conf:.4f}")
            
            except Exception as e:
                logger.error(f"处理图像 {image_file} 时出错: {str(e)}")
    else:
        # 处理单个图像
        try:
            image_path = args.image_path
            logger.info(f"处理单个图像: {image_path}")
            
            # 预测
            boxes, original_image = predict_single_image(
                model, image_path, args.img_size, args.conf_threshold, device, 
                args.model_type, args.generate_heatmap, args.output_dir
            )
            
            # 可视化结果
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(args.output_dir, f"{image_name}_result.jpg")
            visualize_results(original_image, boxes, output_path)
            logger.info(f"结果已保存: {output_path}")
            
            # 打印检测结果
            logger.info(f"检测到 {len(boxes)} 个目标")
            for j, (x1, y1, x2, y2, conf) in enumerate(boxes):
                logger.info(f"  边界框 {j+1}: [x1={int(x1)}, y1={int(y1)}, x2={int(x2)}, y2={int(y2)}], 置信度={conf:.4f}")
                
        except Exception as e:
            logger.error(f"处理图像 {args.image_path} 时出错: {str(e)}")

if __name__ == "__main__":
    main() 