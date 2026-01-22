import torch.nn as nn
from utils import (
    seed_everything, save_checkpoint, load_checkpoint, 
    evaluate_model, visualize_predictions, setup_logger,
    DetectionLoss
)
import torch
import torch.nn.functional as F

class EmbodiedLoss(nn.Module):
    """
    具身智能增强模型的多组分损失函数，包含:
    1. 目标检测损失 - 使用DetectionLoss计算
    2. 主动感知损失 - 鼓励减少不确定性和预测有用的下一个动作
    3. 环境适应损失 - 让模型能够适应不同环境条件
    4. IIET特有损失 - 包括身份转换、反事实和对抗损失(仅用于IIET模型)
    """
    def __init__(self, coord_scale=5.0, noobj_scale=0.5, active_perception_scale=0.1, env_scale=0.1, iiet_scale=0.1):
        super().__init__()
        self.detection_loss = DetectionLoss(coord_scale, noobj_scale)
        self.active_perception_scale = active_perception_scale
        self.env_scale = env_scale
        self.iiet_scale = iiet_scale
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        
    def forward(self, predictions, targets, metadata=None):
        """
        计算具身智能增强模型的损失
        
        参数:
            predictions: 模型预测结果字典，包含:
                - 'detections': 检测结果 [B, max_detections, 5]
                - 'uncertainty': 不确定性图 [B, 1, H, W]
                - 'next_action': 下一个推荐动作 [B, 4]
                - 对于IIET：'z_mean', 'z_logvar', 'counterfactual_realism', 'detector_logits', 'concealer_logits'
            targets: 检测目标边界框 [B, max_detections, 5]
            metadata: 可选的环境元数据
            
        返回:
            总损失和各组分损失的字典
        """
        # 1. 计算检测损失
        detection_loss, detection_loss_components = self.detection_loss(predictions['detections'], targets)
        
        total_loss = detection_loss
        loss_components = {
            'loss': detection_loss,
            'detection_loss': detection_loss,
            'xy_loss': detection_loss_components[0],
            'wh_loss': detection_loss_components[1],
            'obj_loss': detection_loss_components[2],
            'noobj_loss': detection_loss_components[3]
        }
        
        # 2. 如果有不确定性图，计算不确定性损失
        # 目标是尽量减少不确定性
        if 'uncertainty' in predictions and predictions['uncertainty'] is not None:
            uncertainty_map = predictions['uncertainty']
            
            # 确保uncertainty_map是一个标量或单一的特征图
            if uncertainty_map.dim() > 2:
                # 如果是4D [B, C, H, W]，全局池化到 [B, C]
                uncertainty_map = F.adaptive_avg_pool2d(uncertainty_map, 1).squeeze(-1).squeeze(-1)
                
            # 再次确保是2D [B, 1]
            if uncertainty_map.dim() > 2:
                uncertainty_map = uncertainty_map.view(uncertainty_map.size(0), -1).mean(dim=1, keepdim=True)
                
            # 确保数值在0到1之间
            uncertainty_map = torch.clamp(uncertainty_map, 1e-7, 1-1e-7)
            
            # 对不确定性应用熵损失
            # 鼓励模型将不确定性集中在少数区域而不是分散
            uncertainty_loss = torch.mean(
                -uncertainty_map * torch.log(uncertainty_map) 
                - (1 - uncertainty_map) * torch.log(1 - uncertainty_map)
            )
            total_loss = total_loss + self.active_perception_scale * uncertainty_loss
            loss_components['uncertainty_loss'] = uncertainty_loss
        
        # 3. 如果有下一动作预测，计算动作预测损失
        # 这里需要有真实的最佳下一动作作为目标
        # 由于没有这样的标签，我们可以使用启发式方法
        if 'next_action' in predictions and predictions['next_action'] is not None:
            # 这里使用正则化损失，鼓励小的动作值
            # 在实际应用中，应该用真实的最佳动作标签
            action_loss = torch.mean(torch.square(predictions['next_action']))
            total_loss = total_loss + 0.01 * action_loss  # 很小的权重
            loss_components['action_loss'] = action_loss
        
        # 4. 如果有硬样本注意力图，添加注意力损失
        if 'hard_attention' in predictions and predictions['hard_attention'] is not None:
            # 鼓励模型关注少数困难区域
            hard_attention = predictions['hard_attention']
            attention_loss = torch.mean(hard_attention)  # 鼓励稀疏性
            total_loss = total_loss + 0.01 * attention_loss
            loss_components['attention_loss'] = attention_loss
        
        # 5. IIET特有损失
        # 5.1 VAE KL散度损失
        if 'z_mean' in predictions and 'z_logvar' in predictions:
            mu = predictions['z_mean']
            logvar = predictions['z_logvar']
            # 确保mu和logvar是一维或二维张量
            if mu.dim() > 2:
                mu = mu.view(mu.size(0), -1)
            if logvar.dim() > 2:
                logvar = logvar.view(logvar.size(0), -1)
            # KL散度计算
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) * 0.001
            total_loss = total_loss + self.iiet_scale * kl_loss
            loss_components['kl_loss'] = kl_loss
            
        # 5.2 反事实真实性损失
        if 'counterfactual_realism' in predictions:
            cf_realism = predictions['counterfactual_realism']
            # 真实标签 - 我们希望生成的反事实看起来真实
            real_labels = torch.ones_like(cf_realism)
            cf_loss = self.bce_loss(cf_realism, real_labels)
            total_loss = total_loss + self.iiet_scale * cf_loss
            loss_components['cf_loss'] = cf_loss
            
        # 5.3 身份对抗损失
        if 'detector_logits' in predictions and 'concealer_logits' in predictions:
            detector_logits = predictions['detector_logits']
            concealer_logits = predictions['concealer_logits']
            
            # 目标是最大化两种身份之间的差异
            id_loss = -torch.mean(torch.abs(detector_logits - concealer_logits))
            total_loss = total_loss + self.iiet_scale * id_loss
            loss_components['id_loss'] = id_loss
            
        # 5.4 身份门控损失 - 鼓励适度的身份切换
        if 'identity_gate' in predictions:
            gate_values = predictions['identity_gate']
            # 鼓励值接近0.5，表示平衡使用两种身份
            gate_loss = torch.mean((gate_values - 0.5).pow(2))
            total_loss = total_loss + 0.01 * gate_loss
            loss_components['gate_loss'] = gate_loss
        
        return total_loss, [loss_components['xy_loss'], loss_components['wh_loss'], 
                           loss_components['obj_loss'], loss_components['noobj_loss']]

def create_loss_function(args, device, logger):
    logger.info("配置损失函数...")
    if args.model_type == 'fasterrcnn':
        # Faster R-CNN已经包含了损失计算
        criterion = None
        logger.info("损失函数: Faster R-CNN内置损失")
    elif args.model_type in ['embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart']:
        # 具身智能增强模型使用特殊的多组分损失
        criterion = EmbodiedLoss().to(device)
        logger.info("损失函数: 具身智能多组分损失 (检测+主动感知+环境适应)")
    else:
        # 其他模型使用自定义检测损失
        criterion = DetectionLoss().to(device)
        logger.info("损失函数: 自定义检测损失 (边界框+置信度损失)")
    return criterion