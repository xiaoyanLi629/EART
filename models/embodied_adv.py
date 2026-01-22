import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from model_structure.basic import DroneVisionDetector
from model_structure.embodied import EmbodiedDroneDetector

class EmbodiedAdvancedDetector(nn.Module):
    """
    高级具身智能增强的无人机罂粟检测器
    
    基于EmbodiedDroneDetector，增加了以下高级功能:
    1. 增强的多模态融合 - 更深层次的视觉与元数据整合
    2. 高级主动感知系统 - 更精确地预测最佳观察位置和不确定性估计
    3. 更高效的时空记忆管理 - 防止记忆泄漏和噪声积累
    4. 自适应环境感知 - 根据环境状态动态调整检测参数
    5. 硬样本挖掘增强 - 对难以检测的目标给予更多关注
    """
    def __init__(self, 
                 img_size=384, 
                 num_classes=1, 
                 max_detections=20,
                 backbone='vit_tiny_patch16_384',
                 pretrained=True,
                 use_memory=True,
                 use_active_perception=True,
                 memory_size=64,
                 uncertainty_threshold=0.3):
        super().__init__()
        
        # 基础具身智能检测器
        self.base_embodied = EmbodiedDroneDetector(
            img_size=img_size,
            num_classes=num_classes,
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained,
            use_memory=use_memory,
            use_active_perception=use_active_perception,
            memory_size=memory_size
        )
        
        # 配置选项
        self.use_memory = use_memory
        self.use_active_perception = use_active_perception
        self.memory_size = memory_size
        self.uncertainty_threshold = uncertainty_threshold
        self.feature_dim = self.base_embodied.feature_dim
        self.max_detections = max_detections
        
        # 1. 增强的多模态融合
        self.enhanced_fusion = nn.Sequential(
            nn.Conv2d(self.feature_dim, self.feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.feature_dim),
            nn.GELU(),
            nn.Conv2d(self.feature_dim, self.feature_dim, kernel_size=1)
        )
        
        # 2. 硬样本挖掘增强模块
        self.hard_example_enhancer = nn.Sequential(
            nn.Conv2d(self.feature_dim, self.feature_dim//2, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.feature_dim//2),
            nn.GELU(),
            nn.Conv2d(self.feature_dim//2, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 3. 改进的不确定性校准
        if use_active_perception:
            self.uncertainty_calibration = nn.Sequential(
                nn.Conv2d(self.feature_dim, self.feature_dim//2, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.feature_dim//2),
                nn.GELU(),
                nn.Conv2d(self.feature_dim//2, 1, kernel_size=1),
                nn.Sigmoid()
            )
        
        # 4. 记忆噪声过滤器
        if use_memory:
            self.memory_filter = nn.Sequential(
                nn.Linear(self.feature_dim, self.feature_dim//2),
                nn.LayerNorm(self.feature_dim//2),
                nn.GELU(),
                nn.Linear(self.feature_dim//2, self.feature_dim),
                nn.Sigmoid()
            )
        
        # 5. 高级环境适应层
        self.advanced_env_adapter = nn.Sequential(
            nn.Linear(32, 128),  # 元数据编码
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, self.feature_dim * 2)  # 为每个通道生成缩放和偏移参数
        )
    
    def forward(self, x, metadata=None, memory_state=None):
        """
        前向传播
        
        参数:
            x: 输入图像 [B, C, H, W]
            metadata: 元数据 [B, metadata_dim]
            memory_state: 记忆状态 (如果使用记忆)
            
        返回:
            包含检测结果和其他辅助输出的字典
        """
        batch_size = x.shape[0]
        
        # 从基础具身智能检测器获取特征
        if self.use_memory and memory_state is not None:
            # 记忆噪声过滤
            if hasattr(self, 'memory_filter'):
                memory_confidence = self.memory_filter(memory_state)
                filtered_memory = memory_state * memory_confidence
                memory_state = filtered_memory
            
            # 基础前向传播
            base_result = self.base_embodied(x, metadata, memory_state)
        else:
            # 无记忆状态时的前向传播
            base_result = self.base_embodied(x, metadata)
        
        # 获取基础结果
        detections = base_result['detections']
        new_memory_state = base_result.get('memory_state', None)
        next_action = base_result.get('next_action', None)
        uncertainty_map = base_result.get('uncertainty', None)
        
        # 获取特征用于增强处理
        visual_features = self.base_embodied._extract_visual_features(x)
        
        # 1. 增强的多模态融合
        enhanced_features = self.enhanced_fusion(visual_features)
        
        # 2. 环境条件的高级自适应
        if metadata is not None:
            # 使用FiLM技术进行条件归一化
            env_params = self.advanced_env_adapter(metadata)
            gamma, beta = torch.chunk(env_params, 2, dim=1)
            
            # 将参数重塑为适用于特征图的形状
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
            
            # 应用条件归一化
            enhanced_features = gamma * enhanced_features + beta
        
        # 3. 硬样本挖掘增强
        hard_attention = self.hard_example_enhancer(enhanced_features)
        enhanced_detections = detections.clone()
        
        # 应用硬样本关注策略
        # 关注置信度在中等范围的检测框 (可能是困难样本)
        confidence_mask = (detections[..., 4] < 0.5) & (detections[..., 4] > 0.2)
        if confidence_mask.any():
            # 创建一个增强系数张量，默认为1.0（不变）
            confidence_scale = torch.ones_like(enhanced_detections[..., 4])
            
            # 对满足条件的位置设置为1.2（增强系数）
            for i in range(batch_size):
                for j in range(enhanced_detections.size(1)):
                    if confidence_mask[i, j]:
                        confidence_scale[i, j] = 1.2
            
            # 非in-place方式应用增强
            enhanced_detections = torch.cat([
                enhanced_detections[..., :4],  # 保持位置不变
                enhanced_detections[..., 4:] * confidence_scale.unsqueeze(-1)  # 仅增强置信度
            ], dim=-1)
            
            # 确保置信度在有效范围内 (非in-place操作)
            enhanced_detections = torch.cat([
                enhanced_detections[..., :4],  # 保持位置不变
                torch.clamp(enhanced_detections[..., 4:], 0.0, 1.0)  # 裁剪置信度
            ], dim=-1)
        
        # 4. 改进的不确定性校准
        if self.use_active_perception and uncertainty_map is not None:
            calibrated_uncertainty = self.uncertainty_calibration(enhanced_features)
            # 结合原始和校准后的不确定性 (非in-place操作)
            combined_uncertainty = (uncertainty_map + calibrated_uncertainty) / 2.0
            
            # 对高不确定性区域调整动作
            if next_action is not None:
                high_uncert_mask = (combined_uncertainty.mean([2, 3]) > self.uncertainty_threshold).squeeze(-1)
                if high_uncert_mask.any():
                    # 增强高不确定性样本的动作幅度 (非in-place操作)
                    action_scale = 1.0 + (combined_uncertainty.mean([2, 3]).squeeze(-1) - self.uncertainty_threshold) * 2.0
                    action_scale = torch.clamp(action_scale, 1.0, 2.0)
                    next_action = next_action * action_scale.unsqueeze(-1)
            
            # 更新uncertainty_map为合并后的结果
            uncertainty_map = combined_uncertainty
        
        # 返回增强后的结果和辅助输出
        return {
            'detections': enhanced_detections,
            'memory_state': new_memory_state,
            'next_action': next_action,
            'uncertainty': uncertainty_map,
            'hard_attention': hard_attention
        }