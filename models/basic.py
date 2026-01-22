import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class SpatialPyramidAttention(nn.Module):
    """空间金字塔注意力模块 - 处理不同尺度的目标"""
    def __init__(self, dim, levels=[1, 2, 4]):
        super().__init__()
        self.levels = levels
        self.attention_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True)
            ) for _ in levels
        ])
        self.fusion = nn.Conv2d(dim * len(levels), dim, kernel_size=1)
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)
        
    def forward(self, x):
        features = []
        for i, level in enumerate(self.levels):
            # 不同级别的池化
            pool_size = x.shape[-1] // level if level > 1 else 1
            if pool_size > 1:
                pooled = F.avg_pool2d(x, pool_size)
                processed = self.attention_layers[i](pooled)
                upsampled = F.interpolate(processed, size=x.shape[-2:], mode='bilinear', align_corners=False)
            else:
                upsampled = self.attention_layers[i](x)
            features.append(upsampled)
        
        # 融合不同尺度的特征
        fused = torch.cat(features, dim=1)
        output = self.fusion(fused)
        output = self.norm(output)
        output = self.act(output)
        
        return output + x  # 残差连接

class FeatureFusionModule(nn.Module):
    """特征融合模块 - 融合ViT和CNN特征"""
    def __init__(self, dim):
        super().__init__()
        self.conv_fusion = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)
        
        # 自注意力模块增强特征融合
        self.attention = nn.Sequential(
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, vit_features, cnn_features):
        # 确保特征图尺寸一致
        if vit_features.shape[-2:] != cnn_features.shape[-2:]:
            vit_features = F.interpolate(vit_features, size=cnn_features.shape[-2:], mode='bilinear', align_corners=False)
        
        # 融合特征
        fused = torch.cat([vit_features, cnn_features], dim=1)
        fused = self.conv_fusion(fused)
        fused = self.norm(fused)
        fused = self.act(fused)
        
        # 应用注意力
        attention_mask = self.attention(fused)
        output = fused * attention_mask
        
        return output + fused  # 残差连接

class FeatureEnhancementModule(nn.Module):
    """特征增强模块 - 增强罂粟与背景的区分度"""
    def __init__(self, dim):
        super().__init__()
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 8, dim, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # 特征增强卷积
        self.enhance = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # 通道注意力
        channel_att = self.channel_attention(x)
        x = x * channel_att
        
        # 空间注意力
        spatial_att = self.spatial_attention(x)
        x = x * spatial_att
        
        # 特征增强
        output = self.enhance(x)
        
        return output + x  # 残差连接

class DroneVisionDetector(nn.Module):
    """
    用于无人机图像罂粟检测的高级模型 - 结合ViT、CNN特征提取和多尺度检测
    
    特点:
    1. 使用预训练的ViT作为骨干网络
    2. 多尺度特征融合 - 处理不同高度的无人机图像
    3. 空间金字塔注意力模块 - 捕获不同尺度的目标
    4. 更复杂的检测头，包括尺度感知 - 针对大小不一的罂粟检测
    5. 自注意力增强的特征图 - 更好地区分罂粟和背景植被
    """
    def __init__(self, 
                 img_size=384, 
                 num_classes=1, 
                 max_detections=20,
                 backbone='vit_base_patch16_384',
                 pretrained=True):
        super().__init__()
        self.img_size = img_size
        self.max_detections = max_detections
        
        # 使用ViT作为主干网络 (从timm库获取预训练模型)
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            img_size=img_size,
            num_classes=0  # 去掉分类头
        )
        
        # 获取ViT的嵌入维度
        embed_dim = self.backbone.embed_dim
        
        # CNN路径 - 捕获更多局部特征 (特别是纹理)
        self.cnn_path = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, embed_dim, kernel_size=1)
        )
        
        # 空间金字塔注意力 - 处理不同尺度的目标
        self.spatial_pyramid = SpatialPyramidAttention(embed_dim, levels=[1, 2, 4])
        
        # 多尺度特征融合 - 处理不同高度拍摄的罂粟
        self.feature_fusion = FeatureFusionModule(embed_dim)
        
        # 辅助分割头 - 帮助学习罂粟的形状
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1)
        )
        
        # 特征增强模块 - 提高罂粟和背景的区分度
        self.feature_enhancement = FeatureEnhancementModule(embed_dim)
        
        # 检测头 - 预测罂粟位置
        self.detection_head = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, max_detections * 5)  # 每个检测: x, y, w, h, conf
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        # 初始化新添加的层
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # ViT骨干网络处理
        vit_features = self.backbone(x)
        
        # CNN路径处理 - 提取更多的低级特征
        cnn_features = self.cnn_path(x)
        
        # 将ViT特征调整为空间特征格式
        if len(vit_features.shape) == 2:  # 如果是[B, C]格式
            vit_features_2d = vit_features.view(B, -1, 1, 1).expand(-1, -1, 14, 14)
        else:  # 如果是[B, N, C]格式
            # 我们忽略class token，只保留patch tokens
            vit_features_2d = vit_features.permute(0, 2, 1)  # 变为[B, C, N]
            vit_features_2d = vit_features_2d.view(B, -1, 14, 14)  # 假设N=196 (14x14)
        
        # 多尺度特征融合
        fused_features = self.feature_fusion(vit_features_2d, cnn_features)
        
        # 应用空间金字塔注意力
        pyramid_features = self.spatial_pyramid(fused_features)
        
        # 特征增强 - 增强罂粟的表示
        enhanced_features = self.feature_enhancement(pyramid_features)
        
        # 辅助分割头 (训练时使用)
        segmentation_output = self.segmentation_head(enhanced_features)
        
        # 获取全局特征表示
        global_features = F.adaptive_avg_pool2d(enhanced_features, 1).squeeze(-1).squeeze(-1)
        
        # 检测头
        detection_output = self.detection_head(global_features)
        detection_output = detection_output.view(B, self.max_detections, 5)
        
        # 使用sigmoid激活函数限制坐标和置信度在0-1之间
        detection_output = torch.sigmoid(detection_output)
        
        return detection_output