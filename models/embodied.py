import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from model_structure.basic import DroneVisionDetector

class CrossModalAttention(nn.Module):
    """
    跨模态注意力机制 - 将元数据信息融入视觉特征
    """
    def __init__(self, visual_dim, metadata_dim):
        super().__init__()
        
        self.query_proj = nn.Conv2d(visual_dim, visual_dim, kernel_size=1)
        self.key_proj = nn.Linear(metadata_dim, visual_dim)
        self.value_proj = nn.Linear(metadata_dim, visual_dim)
        self.scale = visual_dim ** -0.5
        
    def forward(self, visual_features, metadata_features):
        B, C, H, W = visual_features.shape
        
        # 投影查询、键和值
        queries = self.query_proj(visual_features).view(B, C, -1)  # B, C, H*W
        keys = self.key_proj(metadata_features).unsqueeze(-1)      # B, C, 1
        values = self.value_proj(metadata_features).unsqueeze(-1)  # B, C, 1
        
        # 计算注意力分数
        attention = torch.bmm(queries.permute(0, 2, 1), keys)      # B, H*W, 1
        attention = attention * self.scale
        attention = F.softmax(attention, dim=1)
        
        # 应用注意力
        context = values.repeat(1, 1, H*W) * attention.permute(0, 2, 1)  # B, C, H*W
        context = context.view(B, C, H, W)
        
        # 残差连接
        return visual_features + context

class MultiModalPerceptionModule(nn.Module):
    """
    多模态感知模块 - 整合视觉和元数据特征
    """
    def __init__(self, visual_dim, metadata_dim, output_dim):
        super().__init__()
        
        # 元数据编码器
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )
        
        # 元数据特征投影到2D空间
        self.metadata_spatial = nn.Sequential(
            nn.Linear(256, 14*14),  # 创建空间特征图
            nn.GELU(),
            Rearrange('b (h w) -> b 1 h w', h=14, w=14)  # 重塑为特征图
        )
        
        # 交叉注意力融合
        self.cross_attention = CrossModalAttention(
            visual_dim=visual_dim, 
            metadata_dim=256
        )
        
        # 输出投影
        self.output_projection = nn.Conv2d(visual_dim + 1, output_dim, kernel_size=1)
        
    def forward(self, visual_features, metadata):
        # 编码元数据
        metadata_features = self.metadata_encoder(metadata)
        
        # 创建元数据空间特征图
        metadata_spatial = self.metadata_spatial(metadata_features)
        
        # 根据需要调整特征图大小
        if metadata_spatial.shape[-2:] != visual_features.shape[-2:]:
            metadata_spatial = F.interpolate(
                metadata_spatial, 
                size=visual_features.shape[-2:],
                mode='bilinear', 
                align_corners=False
            )
        
        # 使用交叉注意力融合视觉和元数据特征
        attended_features = self.cross_attention(visual_features, metadata_features)
        
        # 连接空间元数据
        fused_features = torch.cat([attended_features, metadata_spatial], dim=1)
        
        # 最终投影
        output = self.output_projection(fused_features)
        
        return output

class ActivePerceptionModule(nn.Module):
    """
    主动感知模块 - 预测下一个最佳观察位置
    """
    def __init__(self, feature_dim):
        super().__init__()
        
        # 不确定性估计
        self.uncertainty_estimator = nn.Sequential(
            nn.Conv2d(feature_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()  # 输出0-1范围的不确定性图
        )
        
        # 动作预测器 (预测dx, dy, dz, dyaw)
        self.action_predictor = nn.Sequential(
            nn.Conv2d(feature_dim + 1, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),  # dx, dy, dz, dyaw
            nn.Tanh()  # 将动作限制在[-1, 1]范围
        )
        
    def forward(self, features):
        # 估计不确定性
        uncertainty_map = self.uncertainty_estimator(features)
        
        # 将不确定性图与特征连接
        action_input = torch.cat([features, uncertainty_map], dim=1)
        
        # 预测动作
        action = self.action_predictor(action_input)
        
        return action, uncertainty_map


class SpatioTemporalMemoryModule(nn.Module):
    """
    时空记忆模块 - 存储和检索过去的观察
    """
    def __init__(self, feature_dim, memory_size=64):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.memory_size = memory_size
        
        # 内存写入门控
        self.write_gate = nn.Sequential(
            nn.Conv2d(feature_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 记忆更新器
        self.memory_updater = nn.GRUCell(feature_dim, feature_dim)
        
        # 注意力查询
        self.memory_query = nn.Conv2d(feature_dim, feature_dim, kernel_size=1)
        
        # 记忆投影
        self.memory_output = nn.Conv2d(feature_dim, feature_dim, kernel_size=1)
        
    def forward(self, features, metadata, memory_state=None):
        B, C, H, W = features.shape
        
        # 特征全局池化
        global_features = F.adaptive_avg_pool2d(features, 1).squeeze(-1).squeeze(-1)  # B, C
        
        # 如果没有提供记忆状态，初始化为零
        if memory_state is None:
            memory_state = torch.zeros(B, self.memory_size, self.feature_dim, device=features.device)
        
        # 计算写入门控
        write_gate = self.write_gate(features)
        
        # 更新记忆状态
        flattened_features = features.view(B, C, -1).mean(dim=2)  # 平均池化特征
        new_memory = self.memory_updater(flattened_features, memory_state[:, 0, :])
        
        # 更新记忆状态
        new_memory_state = torch.cat([
            new_memory.unsqueeze(1),  # 新记忆
            memory_state[:, :-1, :]   # 旧记忆 (丢弃最后一个)
        ], dim=1)
        
        # 计算查询
        query = self.memory_query(features).view(B, C, -1)  # B, C, H*W
        
        # 内存注意力
        attention_scores = torch.bmm(
            memory_state.view(B, self.memory_size, self.feature_dim),  # B, M, C
            query                                                       # B, C, H*W
        )  # B, M, H*W
        
        attention_weights = F.softmax(attention_scores / (C ** 0.5), dim=1)  # B, M, H*W
        
        # 加权内存
        memory_readout = torch.bmm(
            attention_weights.permute(0, 2, 1),                        # B, H*W, M
            memory_state.view(B, self.memory_size, self.feature_dim)   # B, M, C
        )  # B, H*W, C
        
        # 重塑为特征图
        memory_features = memory_readout.permute(0, 2, 1).view(B, C, H, W)
        
        # 投影输出
        output = self.memory_output(memory_features)
        
        return output, new_memory_state

class EnvironmentAdaptationModule(nn.Module):
    """
    环境适应模块 - 基于环境条件调整特征
    """
    def __init__(self, feature_dim):
        super().__init__()
        
        # 环境条件编码器
        self.env_encoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, feature_dim * 2)  # 为FiLM生成gamma和beta
        )
        
        # 特征调制卷积
        self.modulation_conv = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1)
        )
        
    def forward(self, features, metadata=None):
        # 如果没有元数据，不进行环境调整
        if metadata is None:
            return features
        
        # 编码环境条件
        film_params = self.env_encoder(metadata)
        
        # 分离FiLM参数
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        
        # 重塑为适合特征图的形状
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        
        # 应用特征线性调制 (FiLM)
        modulated_features = gamma * features + beta
        
        # 应用额外的特征调制卷积
        modulated_features = self.modulation_conv(modulated_features)
        
        # 残差连接
        return modulated_features + features


class EmbodiedDroneDetector(nn.Module):
    """
    具身智能增强的无人机罂粟检测器
    
    在DroneVisionDetector基础上增加了:
    1. 多模态感知 - 整合视觉和元数据
    2. 主动感知 - 预测下一个最佳观察位置
    3. 时空记忆 - 存储和利用过去的观察
    4. 环境适应 - 根据环境条件调整检测策略
    """
    def __init__(self, 
                 img_size=384, 
                 num_classes=1, 
                 max_detections=20,
                 backbone='vit_tiny_patch16_384',
                 pretrained=True,
                 use_memory=True,
                 use_active_perception=True,
                 memory_size=64):
        super().__init__()
        
        # 基础检测器 (不创建检测头，只用作特征提取器)
        self.base_detector = DroneVisionDetector(
            img_size=img_size,
            num_classes=num_classes,
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained
        )
        
        # 特征维度
        self.feature_dim = self.base_detector.backbone.embed_dim
        
        # 配置选项
        self.use_memory = use_memory
        self.use_active_perception = use_active_perception
        self.memory_size = memory_size
        
        # 1. 多模态感知模块
        self.multimodal_perception = MultiModalPerceptionModule(
            visual_dim=self.feature_dim,
            metadata_dim=32,  # 元数据维度 (高度、速度、姿态等)
            output_dim=self.feature_dim
        )
        
        # 2. 主动感知模块
        if use_active_perception:
            self.active_perception = ActivePerceptionModule(
                feature_dim=self.feature_dim
            )
        
        # 3. 时空记忆模块
        if use_memory:
            self.memory_module = SpatioTemporalMemoryModule(
                feature_dim=self.feature_dim,
                memory_size=memory_size
            )
            
        # 4. 环境适应模块
        self.environment_adapter = EnvironmentAdaptationModule(
            feature_dim=self.feature_dim
        )
        
        # 集成增强后的检测头
        self.embodied_detection_head = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, max_detections * 5)  # 每个检测: x, y, w, h, conf
        )
        
    def forward(self, x, metadata=None, memory_state=None):
        batch_size = x.shape[0]
        
        # 1. 获取基础视觉特征
        # 只运行到特征提取，不进行最终预测
        with torch.no_grad():
            visual_features = self._extract_visual_features(x)
        
        # 2. 多模态感知
        if metadata is None:
            # 如果没有提供元数据，创建一个空的元数据张量
            metadata = torch.zeros(batch_size, 32, device=x.device)
        
        multimodal_features = self.multimodal_perception(visual_features, metadata)
        
        # 3. 时空记忆更新和检索
        if self.use_memory and memory_state is not None:
            memory_features, new_memory_state = self.memory_module(
                multimodal_features, metadata, memory_state
            )
            # 将当前特征与记忆特征融合
            enhanced_features = torch.cat([multimodal_features, memory_features], dim=1)
        else:
            enhanced_features = multimodal_features
            new_memory_state = None
        
        # 4. 环境适应
        adapted_features = self.environment_adapter(enhanced_features, metadata)
        
        # 5. 主动感知 - 预测下一个最佳观察位置
        if self.use_active_perception:
            next_action, uncertainty_map = self.active_perception(adapted_features)
        else:
            next_action = None
            uncertainty_map = None
        
        # 6. 最终检测预测
        # 从多维特征图获取全局特征表示
        global_features = F.adaptive_avg_pool2d(adapted_features, 1).squeeze(-1).squeeze(-1)
        
        # 最终检测头
        if self.use_memory and memory_state is not None:
            # 将当前特征与记忆特征连接
            detection_input = torch.cat([global_features, memory_features.squeeze(-1).squeeze(-1)], dim=1)
        else:
            # 复制特征以匹配检测头输入维度
            detection_input = torch.cat([global_features, global_features], dim=1)
            
        # 生成检测结果
        detection_output = self.embodied_detection_head(detection_input)
        detection_output = detection_output.view(batch_size, self.base_detector.max_detections, 5)
        detection_output = torch.sigmoid(detection_output)  # 将输出限制在0-1范围内
        
        # 返回检测结果和其他有用信息
        return {
            'detections': detection_output,
            'memory_state': new_memory_state,
            'next_action': next_action,
            'uncertainty': uncertainty_map
        }
    
    def _extract_visual_features(self, x):
        """从基础检测器中提取视觉特征"""
        # 获取ViT特征
        vit_features = self.base_detector.backbone(x)
        
        # 获取CNN路径特征
        cnn_features = self.base_detector.cnn_path(x)
        
        # 将ViT特征调整为空间特征格式
        B = x.shape[0]
        if len(vit_features.shape) == 2:  # 如果是[B, C]格式
            vit_features_2d = vit_features.view(B, -1, 1, 1).expand(-1, -1, 14, 14)
        else:  # 如果是[B, N, C]格式
            # 我们忽略class token，只保留patch tokens
            vit_features_2d = vit_features.permute(0, 2, 1)  # 变为[B, C, N]
            vit_features_2d = vit_features_2d.view(B, -1, 14, 14)  # 假设N=196 (14x14)
        
        # 特征融合
        fused_features = self.base_detector.feature_fusion(vit_features_2d, cnn_features)
        
        # 空间金字塔注意力
        pyramid_features = self.base_detector.spatial_pyramid(fused_features)
        
        # 特征增强
        enhanced_features = self.base_detector.feature_enhancement(pyramid_features)
        
        return enhanced_features