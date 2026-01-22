import logging
import os
from datetime import datetime
import torch
import cv2
import numpy as np
from model import create_model
import sys
# 获取logger
logger = logging.getLogger(__name__)

def configure_logger(args):
    logger.debug(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.debug(f"Python版本: {sys.version}")
    logger.debug(f"PyTorch版本: {torch.__version__}")
    logger.debug(f"CUDA是否可用: {torch.cuda.is_available()}")
    logger.debug("")
    logger.debug("-"*20 + " 训练参数 " + "-"*20)
    logger.debug(f"模型类型: {args.model_type}")
    logger.debug(f"模型大小: {args.model_size}")
    logger.debug(f"数据目录: {args.data_dir}")
    logger.debug(f"图像大小: {args.img_size} x {args.img_size}")
    logger.debug(f"批次大小: {args.batch_size}")
    logger.debug(f"最大检测框数量: {args.max_boxes}")
    logger.debug(f"使用预训练权重: {args.use_pretrained}")
    if args.model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
        logger.debug(f"使用记忆模块: {args.use_memory}")
        logger.debug(f"使用主动感知: {args.use_active_perception}")
        logger.debug(f"记忆大小: {args.memory_size}")
        
        if args.model_type in ['embodied_adv', 'embodied_iiet', 'embodied_eart']:
            logger.debug(f"不确定性阈值: {args.uncertainty_threshold}")
        
        if args.model_type == 'embodied_iiet':
            # 输出IIET特有参数
            logger.debug(f"透视反转模块(PIM): {args.use_pim}")
            logger.debug(f"策略动机建模模块(SMMM): {args.use_smmm}")
            logger.debug(f"反事实推理模块(CRM): {args.use_crm}")
            if args.ablation_mode:
                logger.debug(f"消融实验模式: {args.ablation_mode}")
                
        if args.model_type in ['embodied_eart']:
            # 输出EART特有参数
            logger.debug(f"身份一致性因子: {args.coherence_factor}")
            logger.debug(f"元认知模块(MCG): {args.use_mcg}")
            logger.debug(f"环境适应性评估模块(ESA): {args.use_esa}")
            if args.ablation_mode:
                logger.debug(f"消融实验模式: {args.ablation_mode}")
    logger.debug("-"*50)

    return logger