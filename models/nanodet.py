import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class NanoDetDroneDetector(nn.Module):
    """
    NanoDet: 超轻量级目标检测器
    
    使用ShuffleNetV2作为主干网络，适合在无人机等计算资源受限设备上运行
    """
    def __init__(self, img_size=320, num_classes=1, max_detections=20, pretrained=True):
        super().__init__()
        self.img_size = img_size
        self.num_classes = num_classes
        self.max_detections = max_detections
        
        # 使用ShuffleNetV2作为骨干网络
        try:
            from torchvision.models import shufflenet_v2_x1_0
            self.backbone = shufflenet_v2_x1_0(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        except:
            # 如果无法导入ShuffleNetV2，使用MobileNetV2作为备选
            self.backbone = models.mobilenet_v2(pretrained=pretrained).features
        
        # 特征金字塔网络 (FPN)
        self.fpn_channels = 96
        
        # 检测头
        self.head_channels = 96
        
        # FPN层
        self.lateral_conv1 = nn.Conv2d(1024, self.fpn_channels, 1, 1, 0)  # 适用于ShuffleNetV2
        self.lateral_conv2 = nn.Conv2d(512, self.fpn_channels, 1, 1, 0)
        self.lateral_conv3 = nn.Conv2d(256, self.fpn_channels, 1, 1, 0)
        
        # 平滑层
        self.smooth_conv1 = nn.Conv2d(self.fpn_channels, self.fpn_channels, 3, 1, 1)
        self.smooth_conv2 = nn.Conv2d(self.fpn_channels, self.fpn_channels, 3, 1, 1)
        self.smooth_conv3 = nn.Conv2d(self.fpn_channels, self.fpn_channels, 3, 1, 1)
        
        # GFL (Generalized Focal Loss) 检测头
        self.gfl_cls = nn.Conv2d(self.head_channels, num_classes, 3, 1, 1)
        self.gfl_reg = nn.Conv2d(self.head_channels, 4, 3, 1, 1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_fpn(self, features):
        """构建特征金字塔"""
        c3, c4, c5 = features
        
        # 获取每个特征的通道数
        c3_channels = c3.shape[1]
        c4_channels = c4.shape[1]
        c5_channels = c5.shape[1]
        
        # 如果通道数不匹配，添加适配层
        if c5_channels != self.lateral_conv1.in_channels:
            # 创建适配卷积层
            if not hasattr(self, 'adapt_conv1'):
                self.adapt_conv1 = nn.Conv2d(c5_channels, self.lateral_conv1.in_channels, kernel_size=1, stride=1, padding=0).to(c5.device)
                # 初始化
                nn.init.normal_(self.adapt_conv1.weight, std=0.01)
                nn.init.constant_(self.adapt_conv1.bias, 0)
            c5 = self.adapt_conv1(c5)
        
        if c4_channels != self.lateral_conv2.in_channels:
            if not hasattr(self, 'adapt_conv2'):
                self.adapt_conv2 = nn.Conv2d(c4_channels, self.lateral_conv2.in_channels, kernel_size=1, stride=1, padding=0).to(c4.device)
                nn.init.normal_(self.adapt_conv2.weight, std=0.01)
                nn.init.constant_(self.adapt_conv2.bias, 0)
            c4 = self.adapt_conv2(c4)
        
        if c3_channels != self.lateral_conv3.in_channels:
            if not hasattr(self, 'adapt_conv3'):
                self.adapt_conv3 = nn.Conv2d(c3_channels, self.lateral_conv3.in_channels, kernel_size=1, stride=1, padding=0).to(c3.device)
                nn.init.normal_(self.adapt_conv3.weight, std=0.01)
                nn.init.constant_(self.adapt_conv3.bias, 0)
            c3 = self.adapt_conv3(c3)
        
        # 自顶向下路径
        p5 = self.lateral_conv1(c5)
        p5 = self.smooth_conv1(p5)
        
        # 上采样
        p5_upsampled = F.interpolate(p5, size=c4.shape[-2:], mode='nearest')
        
        p4 = self.lateral_conv2(c4) + p5_upsampled
        p4 = self.smooth_conv2(p4)
        
        # 上采样
        p4_upsampled = F.interpolate(p4, size=c3.shape[-2:], mode='nearest')
        
        p3 = self.lateral_conv3(c3) + p4_upsampled
        p3 = self.smooth_conv3(p3)
        
        # 返回多尺度特征
        return [p3, p4, p5]
    
    def _extract_features(self, x):
        """提取骨干网络特征"""
        # ShuffleNetV2特征提取
        features = []
        c3, c4, c5 = None, None, None
        
        # 处理ShuffleNetV2的特征提取
        # conv1 + maxpool
        x = self.backbone[0](x)  # conv1
        if hasattr(self.backbone, "maxpool"):
            x = self.backbone.maxpool(x)
        
        # stage2
        x = self.backbone[1](x)
        c3 = x  # 保存stage2输出
        
        # stage3
        x = self.backbone[2](x)
        c4 = x  # 保存stage3输出
        
        # stage4
        x = self.backbone[3](x)
        c5 = x  # 保存stage4输出
        
        # 确保所有特征都被捕获
        if c3 is None or c4 is None or c5 is None:
            # 如果无法获取所有特征，使用一种备选方法
            # 将输入通过骨干网络的不同部分
            x_copy = x.clone()
            channels = x_copy.shape[1]
            
            # 创建三个不同尺寸的特征图
            c3 = F.avg_pool2d(x_copy, kernel_size=4)
            c4 = F.avg_pool2d(x_copy, kernel_size=2)
            c5 = x_copy
            
            # 调整特征通道以匹配FPN期望的输入
            c3_channels = c3.shape[1]
            c4_channels = c4.shape[1]
            c5_channels = c5.shape[1]
            
            # 如果FPN层需要不同的通道数，这里需要进行调整
            if hasattr(self, 'lateral_conv3') and c3_channels != self.lateral_conv3.in_channels:
                c3 = F.adaptive_avg_pool2d(c3, output_size=(1, 1)).repeat(1, 1, c3.shape[2], c3.shape[3])
                c3 = c3[:, :self.lateral_conv3.in_channels]
            
            if hasattr(self, 'lateral_conv2') and c4_channels != self.lateral_conv2.in_channels:
                c4 = F.adaptive_avg_pool2d(c4, output_size=(1, 1)).repeat(1, 1, c4.shape[2], c4.shape[3])
                c4 = c4[:, :self.lateral_conv2.in_channels]
            
            if hasattr(self, 'lateral_conv1') and c5_channels != self.lateral_conv1.in_channels:
                c5 = F.adaptive_avg_pool2d(c5, output_size=(1, 1)).repeat(1, 1, c5.shape[2], c5.shape[3])
                c5 = c5[:, :self.lateral_conv1.in_channels]
        
        # 返回多尺度特征
        return [c3, c4, c5]
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入图像张量 [B, C, H, W]
            
        返回:
            检测结果, 形状为 [B, max_detections, 5] (x_center, y_center, width, height, conf)
        """
        batch_size = x.shape[0]
        img_h, img_w = x.shape[2:]
        
        # 提取特征
        features = self._extract_features(x)
        
        # 构建FPN
        fpn_features = self._make_fpn(features)
        
        # 应用检测头
        cls_scores = []
        bbox_preds = []
        
        for feat in fpn_features:
            cls_score = self.gfl_cls(feat)
            bbox_pred = self.gfl_reg(feat)
            
            # 重塑为 [B, num_classes, H*W]
            cls_score = cls_score.permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes)
            
            # 重塑为 [B, 4, H*W]
            bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
            
            cls_scores.append(cls_score)
            bbox_preds.append(bbox_pred)
        
        # 连接所有预测
        cls_scores = torch.cat(cls_scores, dim=1)
        bbox_preds = torch.cat(bbox_preds, dim=1)
        
        # 应用sigmoid获取置信度
        cls_scores = cls_scores.sigmoid()
        
        # 处理预测以形成标准格式 [B, max_detections, 5]
        # 1. 首先获取每个类别的top-k预测
        scores, _ = cls_scores.max(dim=-1)
        
        # 2. 为每个批次样本获取top-k检测
        topk = min(self.max_detections, scores.shape[1])
        topk_scores, topk_inds = torch.topk(scores, topk, dim=1)
        
        # 3. 收集对应的边界框预测
        topk_bboxes = torch.gather(bbox_preds, 1, 
                                   topk_inds.unsqueeze(-1).expand(-1, -1, 4))
        
        # 4. 转换为中心点坐标格式 [x_center, y_center, width, height]
        # 假设bbox_preds的格式为 [x1, y1, x2, y2]
        x1, y1, x2, y2 = topk_bboxes.unbind(-1)
        
        # 计算中心点坐标
        x_center = (x1 + x2) / 2.0 / img_w
        y_center = (y1 + y2) / 2.0 / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        
        # 组合成最终格式
        detections = torch.stack([x_center, y_center, width, height, topk_scores], dim=-1)
        
        # 填充到max_detections
        if topk < self.max_detections:
            padding = torch.zeros(batch_size, self.max_detections - topk, 5, device=x.device)
            detections = torch.cat([detections, padding], dim=1)
        
        return detections