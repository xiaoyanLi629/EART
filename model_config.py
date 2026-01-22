import logging
import os
from datetime import datetime
import torch
import cv2
import numpy as np
from model import create_model
# 获取logger
logger = logging.getLogger(__name__)

def configure_model_kwargs(args):
    model_kwargs = {'pretrained': args.use_pretrained}  # 添加预训练参数
    if args.model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
        model_kwargs['use_memory'] = args.use_memory
        model_kwargs['use_active_perception'] = args.use_active_perception
        model_kwargs['memory_size'] = args.memory_size
        
        if args.model_type in ['embodied_adv', 'embodied_iiet', 'embodied_eart']:
            model_kwargs['uncertainty_threshold'] = args.uncertainty_threshold
            
        if args.model_type == 'embodied_iiet':
            # 处理IIET特有参数 - 根据命令行参数设置
            model_kwargs['use_pim'] = args.use_pim
            model_kwargs['use_smmm'] = args.use_smmm
            model_kwargs['use_crm'] = args.use_crm
            
            # 如果指定了ablation_mode，它会覆盖上面的设置
            if args.ablation_mode:
                if args.ablation_mode == 'full':
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = True
                elif args.ablation_mode == 'no_pim':
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = True
                elif args.ablation_mode == 'no_smmm':
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = True
                elif args.ablation_mode == 'no_crm':
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = False
                elif args.ablation_mode == 'only_pim':
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = False
                elif args.ablation_mode == 'only_smmm':
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = False
                elif args.ablation_mode == 'only_crm':
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = True
                elif args.ablation_mode == 'baseline':
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = False
                else:
                    raise ValueError(f"不支持的ablation模式: {args.ablation_mode}")

            # 在设置完所有参数后，打印最终状态
            print(f"最终模块配置 - ablation_mode: {args.ablation_mode}")
            print(f"PIM: {model_kwargs['use_pim']}, SMMM: {model_kwargs['use_smmm']}")
            
            # 记录最终使用的模块状态
            logger.debug(f"最终使用状态 - PIM: {model_kwargs['use_pim']}, SMMM: {model_kwargs['use_smmm']}")
            
        if args.model_type == 'embodied_eart':
            # 处理EART特有参数
            model_kwargs['use_pim'] = True
            model_kwargs['use_smmm'] = True
            model_kwargs['use_crm'] = True
            model_kwargs['use_mcg'] = True
            model_kwargs['use_esa'] = True
            model_kwargs['coherence_factor'] = args.coherence_factor
            
            # 如果指定了ablation_mode，它会覆盖上面的设置
            if args.ablation_mode:
                if args.ablation_mode == 'full':
                    # 确保所有模块都被启用
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = True
                    model_kwargs['use_mcg'] = True
                    model_kwargs['use_esa'] = True
                if args.ablation_mode == 'no_pim':
                    # 禁用PIM模块
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = True
                    model_kwargs['use_mcg'] = True
                    model_kwargs['use_esa'] = True
                if args.ablation_mode == 'no_smmm':
                    # 禁用SMMM模块
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = True
                    model_kwargs['use_mcg'] = True
                    model_kwargs['use_esa'] = True
                if args.ablation_mode == 'no_crm':
                    # 禁用CRM模块
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = False
                    model_kwargs['use_mcg'] = True
                    model_kwargs['use_esa'] = True
                if args.ablation_mode == 'no_mcg':
                    # 禁用MCG模块
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = True
                    model_kwargs['use_mcg'] = False
                    model_kwargs['use_esa'] = True
                if args.ablation_mode == 'no_esa':
                    # 禁用ESA模块
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = True
                    model_kwargs['use_mcg'] = True
                    model_kwargs['use_esa'] = False
                if args.ablation_mode == 'only_pim':
                    # 仅启用PIM模块
                    model_kwargs['use_pim'] = True
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = False
                    model_kwargs['use_mcg'] = False
                    model_kwargs['use_esa'] = False
                if args.ablation_mode == 'only_smmm':
                    # 仅启用SMMM模块
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = True
                    model_kwargs['use_crm'] = False
                    model_kwargs['use_mcg'] = False
                    model_kwargs['use_esa'] = False
                if args.ablation_mode == 'only_crm':
                    # 仅启用CRM模块
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = True
                    model_kwargs['use_mcg'] = False
                    model_kwargs['use_esa'] = False
                if args.ablation_mode == 'only_mcg':
                    # 仅启用MCG模块
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = False
                    model_kwargs['use_mcg'] = True
                    model_kwargs['use_esa'] = False
                if args.ablation_mode == 'only_esa':
                    # 仅启用ESA模块
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = False
                    model_kwargs['use_mcg'] = False
                    model_kwargs['use_esa'] = True
                if args.ablation_mode == 'baseline':
                    # 禁用所有模块
                    model_kwargs['use_pim'] = False
                    model_kwargs['use_smmm'] = False
                    model_kwargs['use_crm'] = False
                    model_kwargs['use_mcg'] = False
                    model_kwargs['use_esa'] = False

                # 可以添加其他ablation模式的情况
            
            # 记录最终使用的模块状态
            logger.debug(f"最终使用状态 - PIM: {model_kwargs['use_pim']}, SMMM: {model_kwargs['use_smmm']}, MCG: {model_kwargs['use_mcg']}, ESA: {model_kwargs['use_esa']}")
    
    return model_kwargs

def create_model_config(args, device):
    """
    根据参数创建并返回模型实例
    
    参数:
        args: 包含模型配置参数的argparse命名空间
        device: 要使用的设备(CPU/GPU)
        
    返回:
        创建好的模型实例
    """
    
    # 配置模型参数
    model_kwargs = configure_model_kwargs(args)
    
    # 创建模型
    model = create_model(
        model_type=args.model_type,
        model_size=args.model_size,
        img_size=args.img_size,
        max_detections=args.max_boxes,
        **model_kwargs
    ).to(device)
    
    return model

