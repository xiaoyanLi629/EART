import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import torchvision.models as models
import timm

import warnings
import math

# 抑制timm加载预训练模型时的 "Unexpected keys" 警告
warnings.filterwarnings("ignore", message="Unexpected key\(s\) in state_dict.*")
warnings.filterwarnings("ignore", message=".*Missing key\(s\) in state_dict.*")

from model_structure.basic import DroneVisionDetector
from model_structure.rtdetr import RTDETRDroneDetector
from model_structure.fasterrcnn import FasterRCNNDroneDetector
from model_structure.nanodet import NanoDetDroneDetector
from model_structure.yolov11 import YOLOv11DroneDetector
from model_structure.yolov7 import YOLOv7DroneDetector

from model_structure.embodied import EmbodiedDroneDetector
from model_structure.embodied_adv import EmbodiedAdvancedDetector
# from model_structure.embodied_iiet import EmbodiedIIET
from model_structure.embodied_iiet_new import EmbodiedIIET
# from model_structure.embodied_eart import EmbodiedEART
from model_structure.embodied_eart_new import EmbodiedEART

from model_structure.model_kwargs import create_model_config_embodied
from model_structure.model_kwargs import create_model_config_embodied_adv
from model_structure.model_kwargs import create_model_config_iiet
# from model_structure.model_kwargs import create_model_config_eart
from model_structure.model_kwargs import create_model_config_eart

def create_model(model_type='basic', model_size='tiny', img_size=224, max_detections=20, pretrained=True, coherence_factor=0.5, **kwargs):
    """
    统一的模型创建函数，可以创建不同类型的无人机检测模型
    
    参数:
        model_type: 模型类型 ('basic', 'yolov11', 'yolov7', 'fasterrcnn', 'rtdetr', 'nanodet', 'embodied', 'embodied_adv','embodied_iiet', 'embodied_eart')
        model_size: ViT主干网络大小 ('tiny', 'small', 'base', 'large')
        img_size: 输入图像大小
        max_detections: 每张图像最大检测框数量
        pretrained: 是否使用预训练的权重
        **kwargs: 额外的模型特定参数
            - 对于'embodied'和'embodied_adv'模型: use_memory, use_active_perception, memory_size
            - 仅对于'embodied_adv'模型: uncertainty_threshold
            - 对于'embodied_iiet'模型: use_memory, use_active_perception, memory_size, uncertainty_threshold, 
                                     use_pim, use_smmm, use_crm
            - 对于'embodied_eart'模型: 所有的IIET参数 + coherence_factor, use_mcg, use_esa
    
    返回:
        无人机检测模型实例
    """
    # 根据模型大小选择backbone
    backbone_map = {
        'tiny': f'vit_tiny_patch16_{img_size}',
        'small': f'vit_small_patch16_{img_size}',
        'base': f'vit_base_patch16_{img_size}',
        'large': f'vit_large_patch16_{img_size}'
    }
    
    backbone = backbone_map.get(model_size, backbone_map['tiny'])
    
    # 获取设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 根据模型类型创建相应的模型
    if model_type == 'basic':
        # 创建基础无人机检测模型
        model = DroneVisionDetector(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained
        )
    elif model_type == 'yolov7':
        # 创建YOLO v7无人机检测模型
        model = YOLOv7DroneDetector(
            weights_path='yolov7.pt',
            device=device
        )
    elif model_type == 'yolov11':
        # 创建YOLO v11无人机检测模型
        model = YOLOv11DroneDetector(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            pretrained=pretrained
        )
    elif model_type == 'fasterrcnn':
        # 创建Faster R-CNN无人机检测模型
        model = FasterRCNNDroneDetector(
            num_classes=1,  # 罂粟类别
            pretrained=pretrained,
            max_detections=max_detections
        )
    elif model_type == 'rtdetr':
        # 创建RT-DETR无人机检测模型
        model = RTDETRDroneDetector(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            pretrained=pretrained
        )
    elif model_type == 'nanodet':
        # 创建NanoDet无人机检测模型
        model = NanoDetDroneDetector(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            pretrained=pretrained
        )
    elif model_type == 'embodied':
        
        use_memory, use_active_perception, memory_size = create_model_config_embodied(kwargs)
        # 创建具身智能增强的无人机检测模型
        model = EmbodiedDroneDetector(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained,
            use_memory=use_memory,
            use_active_perception=use_active_perception,
            memory_size=memory_size
        )
    elif model_type == 'embodied_adv':
        
        use_memory, use_active_perception, memory_size, uncertainty_threshold = create_model_config_embodied_adv(kwargs)
        # 创建高级具身智能无人机检测模型
        model = EmbodiedAdvancedDetector(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained,
            use_memory=use_memory,
            use_active_perception=use_active_perception,
            memory_size=memory_size,
            uncertainty_threshold=uncertainty_threshold
        )
    elif model_type == 'embodied_iiet':
        
        use_memory, use_active_perception, memory_size, uncertainty_threshold, use_pim, use_smmm, use_crm = create_model_config_iiet(kwargs)
        # 创建IIET无人机检测模型
        model = EmbodiedIIET(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained,
            use_memory=use_memory,
            use_active_perception=use_active_perception,
            memory_size=memory_size,
            uncertainty_threshold=uncertainty_threshold,
            use_pim=use_pim,
            use_smmm=use_smmm,
            use_crm=use_crm,
            coherence_factor=coherence_factor
        )
    elif model_type == 'embodied_eart':

        use_memory, use_active_perception, memory_size, uncertainty_threshold, coherence_factor, use_pim, use_smmm, use_crm, use_mcg, use_esa = create_model_config_eart(kwargs)
        # 创建EART无人机检测模型
        model = EmbodiedEART(
            img_size=img_size,
            num_classes=1,  # 罂粟类别
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained,
            use_memory=use_memory,
            use_active_perception=use_active_perception,
            memory_size=memory_size,
            uncertainty_threshold=uncertainty_threshold,
            coherence_factor=coherence_factor,
            use_pim=use_pim,
            use_smmm=use_smmm,
            use_crm=use_crm,
            use_mcg=use_mcg,
            use_esa=use_esa
        )

    else:
        raise ValueError(f"不支持的模型类型: {model_type}, 请选择 'basic', 'embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart', 'yolov11', 'fasterrcnn', 'rtdetr', 或 'nanodet'")
    
    return model