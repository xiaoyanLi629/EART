#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import torch
import argparse
import warnings
import io
from torchinfo import summary
from datetime import datetime
import torch.nn as nn
import torchvision.models as models
import timm

# 抑制警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Unexpected key\(s\) in state_dict.*")
warnings.filterwarnings("ignore", message=".*Missing key\(s\) in state_dict.*")
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # 禁用albumentations更新检查

# 导入自定义模块
from model import create_poppy_detector, create_embodied_detector, create_drone_detector

def parse_args():
    parser = argparse.ArgumentParser(description='打印无人机罂粟检测模型结构')
    parser.add_argument('--model_size', type=str, default='tiny', 
                        choices=['tiny', 'small', 'base', 'large'],
                        help='模型大小')
    parser.add_argument('--img_size', type=int, default=224, 
                        help='图像输入大小')
    parser.add_argument('--max_boxes', type=int, default=20, 
                        help='每张图像最大边界框数量')
    parser.add_argument('--batch_size', type=int, default=2, 
                        help='批次大小')
    parser.add_argument('--model_path', type=str, default=None, 
                        help='模型检查点路径，如不提供则使用预训练权重')
    parser.add_argument('--output_md', type=str, default=None,
                        help='输出Markdown文件路径，如不提供则默认为model_structure_{model_size}_{datetime}.md')
    parser.add_argument('--no-detailed', dest='detailed', action='store_false',
                        help='使用此参数可生成不包含详细层级结构的简洁版报告')
    parser.set_defaults(detailed=True)
    
    args = parser.parse_args()
    return args

def print_model_structure(model, input_size=(2, 3, 224, 224), output_buffer=None, include_details=True):
    """打印模型结构的详细信息，并可选择性地将输出写入buffer"""
    # 如果提供了输出buffer，将print重定向到buffer
    original_stdout = None
    if output_buffer:
        original_stdout = sys.stdout
        sys.stdout = output_buffer
    
    # 计算各部分参数
    total_params = 0
    backbone_params = 0
    cnn_path_params = 0
    spatial_pyramid_params = 0
    feature_fusion_params = 0
    feature_enhancement_params = 0
    detection_head_params = 0
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        
        if 'backbone' in name:
            backbone_params += param_count
        elif 'cnn_path' in name:
            cnn_path_params += param_count
        elif 'spatial_pyramid' in name:
            spatial_pyramid_params += param_count
        elif 'feature_fusion' in name:
            feature_fusion_params += param_count
        elif 'feature_enhancement' in name:
            feature_enhancement_params += param_count
        elif 'detection_head' in name:
            detection_head_params += param_count
    
    # 创建示例输入，测试推理性能
    device = next(model.parameters()).device
    dummy_input = torch.randn(input_size).to(device)
    
    # 测试前向传播时间
    with torch.no_grad():
        # 预热
        for _ in range(5):
            _ = model(dummy_input)
        
        # 计时
        import time
        start_time = time.time()
        iterations = 10
        for _ in range(iterations):
            _ = model(dummy_input)
        end_time = time.time()
    
    avg_time = (end_time - start_time) / iterations
    
    # 打印模型概览部分
    print("# 无人机罂粟检测模型结构报告")
    print("\n## 模型概览")
    print("- **模型名称**: DroneVisionPoppyDetector ({})".format(model_size_to_name(model.backbone)))
    print("- **图像尺寸**: {}x{}".format(input_size[2], input_size[3]))
    print("- **最大检测框数**: {}".format(model.max_detections))
    print("- **主干网络**: {}".format(model.backbone.__class__.__name__))
    print("- **CNN路径层数**: {}".format(len(list(model.cnn_path))))
    print("- **空间金字塔注意力级别**: {}".format(len(model.spatial_pyramid.levels)))
    
    # 打印参数统计
    print("\n## 参数统计")
    print("| 模块 | 参数数量 | 占比 |")
    print("| --- | --- | --- |")
    print(f"| ViT骨干网络 | {backbone_params:,} | {backbone_params/total_params*100:.2f}% |")
    print(f"| CNN路径 | {cnn_path_params:,} | {cnn_path_params/total_params*100:.2f}% |")
    print(f"| 空间金字塔注意力 | {spatial_pyramid_params:,} | {spatial_pyramid_params/total_params*100:.2f}% |")
    print(f"| 特征融合模块 | {feature_fusion_params:,} | {feature_fusion_params/total_params*100:.2f}% |")
    print(f"| 特征增强模块 | {feature_enhancement_params:,} | {feature_enhancement_params/total_params*100:.2f}% |")
    print(f"| 检测头 | {detection_head_params:,} | {detection_head_params/total_params*100:.2f}% |")
    print(f"| **总参数量** | **{total_params:,}** | **100%** |")
    
    # 打印推理性能
    print("\n## 推理性能")
    print("| 指标 | 值 |")
    print("| --- | --- |")
    print(f"| 批次大小 | {input_size[0]} |")
    print(f"| 平均推理时间 | {avg_time*1000:.2f} ms |")
    print(f"| 每张图像推理时间 | {avg_time*1000/input_size[0]:.2f} ms |")
    print(f"| 推理速度 | {input_size[0]/avg_time:.2f} 图像/秒 |")
    
    # 打印模型架构特点
    print("\n## 模型架构特点")
    print("1. **双路径特征提取**:")
    print("   - Vision Transformer (ViT) 路径: 提取全局语义特征")
    print("   - CNN路径: 提取局部纹理特征")
    print("\n2. **空间金字塔注意力**:")
    print("   - 多尺度上下文建模")
    print("   - 三个尺度级别处理不同大小的罂粟目标")
    print("\n3. **特征融合模块**:")
    print("   - 融合ViT和CNN路径提取的特征")
    print("   - 使用通道注意力机制加权融合")
    print("\n4. **特征增强模块**:")
    print("   - 通道注意力: 强化重要通道")
    print("   - 空间注意力: 关注关键区域")
    print("   - 增强特征表达能力")
    print("\n5. **检测头**:")
    print("   - 预测框坐标和置信度")
    print("   - 支持每张图像最多{}个检测框".format(model.max_detections))
    
    # 打印应用场景
    print("\n## 应用场景")
    print("- 无人机高空俯拍罂粟检测")
    print("- 复杂背景下的小目标识别")
    print("- 需要全局和局部特征结合的对象检测任务")
    
    # 如果需要详细的层级结构，添加详细信息部分
    if include_details:
        print("\n" + "="*80)
        print("# 详细层级结构")
        print("="*80)
        
        print("\n## 层级结构详情")
        print("```")
        model_stats = summary(model, input_size=input_size, depth=4, 
                              col_names=["input_size", "output_size", "num_params", "params_percent"],
                              verbose=2)
        print("```")
    
    # 恢复stdout
    if original_stdout:
        sys.stdout = original_stdout

def model_size_to_name(backbone):
    """根据骨干网络参数量推断模型大小名称"""
    total_params = sum(p.numel() for p in backbone.parameters())
    
    if total_params < 10_000_000:  # 小于1000万
        return "Tiny"
    elif total_params < 20_000_000:  # 小于2000万
        return "Small"
    elif total_params < 100_000_000:  # 小于1亿
        return "Base"
    else:
        return "Large"

def main():
    import sys
    args = parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    model = create_poppy_detector(
        model_size=args.model_size,
        img_size=args.img_size,
        max_detections=args.max_boxes,
        pretrained=args.model_path is None  # 如果没有提供模型路径，使用预训练权重
    )
    
    # 如果提供了模型路径，加载模型权重
    if args.model_path:
        checkpoint = torch.load(args.model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型权重: {args.model_path}")
    
    model = model.to(device)
    
    # 创建model_structure目录（如果不存在）
    os.makedirs('model_structure', exist_ok=True)
    
    # 确定输出文件名
    if args.output_md:
        output_file = os.path.join('model_structure', args.output_md)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join('model_structure', f'drone_model_{args.model_size}_{timestamp}.md')
    
    # 将stdout重定向到StringIO以捕获输出
    output_buffer = io.StringIO()
    
    # 打印模型结构
    input_size = (args.batch_size, 3, args.img_size, args.img_size)
    print_model_structure(model, input_size, output_buffer, args.detailed)
    
    # 将捕获的输出写入文件
    with open(output_file, 'w') as f:
        f.write(output_buffer.getvalue())
        f.write("\n\n---\n\n")
        f.write(f"*此报告由DroneVisionPoppyDetector模型分析工具自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
    
    print(f"\n模型结构信息已保存到: {output_file}")

if __name__ == "__main__":
    main() 