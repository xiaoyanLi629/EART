import torch
import logging
from model import create_drone_detector

def load_checkpoint(model, checkpoint_path, device):
    logger = logging.getLogger(__name__)
    start_epoch = 0
    optimizer = None
    best_map = 0.0
    if checkpoint_path:
        logger.info(f"从检查点恢复: {checkpoint_path}")
        if args.new_optimizer:
            # 只加载模型权重，不加载优化器状态
            logger.info("使用新的优化器")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint['epoch']
            best_map = checkpoint.get('best_map', 0.0)
        else:
            # 加载模型权重和优化器状态
            model, optimizer, start_epoch, _, best_map = load_checkpoint(model, optimizer, checkpoint_path, device)
        
        logger.info(f"从轮次 {start_epoch} 继续训练")

    return model, optimizer, start_epoch, best_map