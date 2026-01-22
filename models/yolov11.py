import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class YOLOv11DroneDetector(nn.Module):
    """
    YOLO v11模型用于无人机罂粟检测
    
    特点:
    1. 轻量级骨干网络，适合在无人机上部署
    2. 多尺度特征融合，处理不同大小的目标
    3. 高效的特征提取路径，降低计算复杂度
    4. 自适应锚框机制，针对罂粟目标优化
    5. 专门为边缘设备优化的模型结构
    """
    def __init__(self, img_size=416, num_classes=1, max_detections=20, pretrained=True):
        super().__init__()
        self.img_size = img_size
        self.max_detections = max_detections
        self.num_classes = num_classes
        
        # 基础骨干网络 - 使用轻量级的MobileNetV3或EfficientNet
        try:
            if pretrained:
                self.backbone = timm.create_model('mobilenetv3_small_100', pretrained=True, features_only=True)
            else:
                self.backbone = timm.create_model('mobilenetv3_small_100', pretrained=False, features_only=True)
            
            # 获取特征图通道数
            self.feat_channels = self.backbone.feature_info.channels()
        except Exception as e:
            # 创建自定义的MobileNetV3结构
            # 定义一个简化版的MobileNetV3结构，返回多个特征层
            from torchvision.models import mobilenet_v3_small
            
            # 基础网络
            self.base_model = mobilenet_v3_small(pretrained=False)
            
            # 创建一个特征提取函数，类似于features_only=True的行为
            self.backbone = self._create_fallback_backbone()
            
            # 手动定义特征通道数（根据MobileNetV3 small的标准通道数）
            self.feat_channels = [16, 16, 24, 40, 48, 96, 576]
        
        # 特征金字塔网络 (FPN)
        self.fpn = YOLOv11FPN(self.feat_channels)
        
        # 预测头 - 分别对三个不同尺度进行预测
        self.prediction_layers = nn.ModuleList([
            YOLOv11PredictionHead(128, num_classes, num_anchors=3),  # 小目标
            YOLOv11PredictionHead(256, num_classes, num_anchors=3),  # 中目标
            YOLOv11PredictionHead(512, num_classes, num_anchors=3),  # 大目标
        ])
        
        # 锚框 - 为罂粟检测优化的尺寸 (宽x高比例)
        # 注意: 实际应用中，应根据数据集中罂粟的大小分布进行聚类得到
        self.anchors = torch.tensor([
            # 小尺度锚框
            [[0.028, 0.035], [0.051, 0.048], [0.085, 0.071]],
            # 中尺度锚框
            [[0.11, 0.097], [0.145, 0.135], [0.214, 0.184]],
            # 大尺度锚框
            [[0.285, 0.341], [0.415, 0.4], [0.512, 0.511]]
        ])
        
        # 初始化权重
        self._init_weights()
    
    def _create_fallback_backbone(self):
        """创建备用的特征提取网络，以防预训练模型加载失败"""
        class FallbackFeatureExtractor:
            def __init__(self, base_model):
                self.base_model = base_model
                # 提取特征层部分
                self.features = base_model.features
                
            def __call__(self, x):
                features = []
                # 第一个特征: conv层输出
                x = self.features[0](x)  # Conv2d
                features.append(x.clone())
                
                # 第二个特征: 第一个bneck块输出
                x = self.features[1](x)  # 第一个bneck块
                features.append(x.clone())
                
                # 第三个特征: 第二个bneck块输出
                x = self.features[2](x)  # 第二个bneck块
                features.append(x.clone())
                
                # 第四个特征: 第四个bneck块输出
                x = self.features[3](x)  # 第三个bneck块
                x = self.features[4](x)  # 第四个bneck块
                features.append(x.clone())
                
                # 第五个特征: 第六个bneck块输出
                x = self.features[5](x)  # 第五个bneck块
                x = self.features[6](x)  # 第六个bneck块
                features.append(x.clone())
                
                # 第六个特征: 第八个bneck块输出
                x = self.features[7](x)  # 第七个bneck块
                x = self.features[8](x)  # 第八个bneck块
                features.append(x.clone())
                
                # 第七个特征: 最后一个卷积
                x = self.features[9](x)  # 第九个bneck块
                x = self.features[10](x)  # 第十个bneck块
                x = self.features[11](x)  # 最后一个卷积
                features.append(x.clone())
                
                return features
        
        return FallbackFeatureExtractor(self.base_model)
    
    def _init_weights(self):
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """前向传播"""
        batch_size = x.shape[0]
        
        # 提取基础特征
        features = self.backbone(x)
        
        # 通过FPN生成多尺度特征
        fpn_features = self.fpn(features)
        
        # 对每个尺度进行预测
        predictions = []
        for i, feat in enumerate(fpn_features):
            pred = self.prediction_layers[i](feat)
            predictions.append(pred)
        
        # 转换预测结果到标准格式
        # 将每个预测结果处理成 [batch_size, max_detections, 5] 的形式
        # 其中 5 表示 [x, y, w, h, conf]
        final_predictions = self._process_predictions(predictions, batch_size)
        
        return final_predictions
    
    def _process_predictions(self, predictions, batch_size):
        """
        处理原始预测结果，转换成标准格式
        将网格坐标和锚框解码为绝对坐标
        应用sigmoid到坐标和置信度
        """
        all_detections = []
        
        # 处理每个尺度的预测
        for level, pred in enumerate(predictions):
            # 预测形状: [batch_size, num_anchors*(5+num_classes), grid_h, grid_w]
            
            # 重塑为 [batch_size, num_anchors, grid_h, grid_w, 5+num_classes]
            B, _, H, W = pred.shape
            num_anchors = 3
            num_attribs = 5 + self.num_classes
            
            pred = pred.view(B, num_anchors, num_attribs, H, W)
            pred = pred.permute(0, 1, 3, 4, 2)  # [B, anchors, H, W, 5+classes]
            
            # 对每个网格单元应用锚框
            grid_y, grid_x = torch.meshgrid(torch.arange(H, device=pred.device),
                                           torch.arange(W, device=pred.device),
                                           indexing='ij')
            
            # 创建预测XY的副本，避免in-place操作
            pred_xy = torch.sigmoid(pred[..., :2].clone())
            
            # 计算绝对坐标（避免就地修改）
            grid_x_expanded = grid_x.unsqueeze(0).to(pred.device)
            grid_y_expanded = grid_y.unsqueeze(0).to(pred.device)
            
            # 添加网格偏移并归一化（避免in-place操作）
            pred_x = (pred_xy[..., 0] + grid_x_expanded) / W
            pred_y = (pred_xy[..., 1] + grid_y_expanded) / H
            
            # 确保坐标在0-1范围内
            pred_x = torch.clamp(pred_x, 0.0, 1.0)
            pred_y = torch.clamp(pred_y, 0.0, 1.0)
            pred_xy_final = torch.stack([pred_x, pred_y], dim=-1)
            
            # 应用锚框尺寸（避免in-place操作和NaN值）
            anchors = self.anchors[level].to(pred.device)
            anchors_reshaped = anchors.view(1, 3, 1, 1, 2)
            
            # 安全地应用指数函数，防止NaN值
            # 限制宽高预测在合理范围内
            # 首先裁剪输入值，防止exp导致数值过大
            pred_wh_raw = torch.clamp(pred[..., 2:4], -20.0, 2.0)  # 限制在一个合理范围内
            # 应用指数函数并乘以锚框尺寸
            pred_wh = torch.exp(pred_wh_raw) * anchors_reshaped
            
            # 限制宽高不超过1.0，避免预测框超出图像范围
            pred_wh = torch.clamp(pred_wh, 0.0, 1.0)
            
            # 应用sigmoid到置信度（避免in-place操作）
            pred_conf = torch.sigmoid(pred[..., 4:5].clone())
            
            # 将所有预测连接起来 [x, y, w, h, conf]
            pred_bbox = torch.cat([pred_xy_final, pred_wh, pred_conf], dim=-1)
            
            # 展平预测结果 [B, anchors*H*W, 5]
            pred_bbox = pred_bbox.reshape(B, -1, 5)
            
            # 添加到所有检测结果
            all_detections.append(pred_bbox)
        
        # 连接所有尺度的预测
        all_detections = torch.cat(all_detections, dim=1)
        
        # 按置信度排序并限制最大检测数量
        # 创建新的张量来存储最终检测结果，避免inplace操作
        final_detections = torch.zeros(batch_size, self.max_detections, 5, device=all_detections.device)
        
        for b in range(batch_size):
            # 获取该批次的所有检测结果
            batch_detections = all_detections[b]
            
            # 按置信度排序（用sort不是就地操作）
            scores = batch_detections[:, 4]
            _, indices = torch.sort(scores, descending=True)
            
            # 选择top-k检测
            top_k = min(self.max_detections, len(indices))
            top_indices = indices[:top_k]
            
            # 将所选检测结果放入最终结果中
            if top_k > 0:
                # 使用索引操作而不是就地赋值
                selected_detections = batch_detections[top_indices]
                
                # 创建临时变量以避免in-place操作
                selected_xy = torch.clamp(selected_detections[:, :2], 0.0, 1.0)
                selected_wh = torch.clamp(selected_detections[:, 2:4], 0.0, 1.0)
                selected_conf = torch.clamp(selected_detections[:, 4:5], 0.0, 1.0)
                
                # 将处理后的变量连接起来
                selected_detections_processed = torch.cat([selected_xy, selected_wh, selected_conf], dim=1)
                
                # 将处理后的检测结果复制到final_detections
                final_detections[b, :top_k] = selected_detections_processed
        
        return final_detections

class YOLOv11FPN(nn.Module):
    """YOLO v11的特征金字塔网络"""
    def __init__(self, in_channels):
        super().__init__()
        
        # MobileNetV3 small 的特征图通道数通常是:
        # [16, 16, 24, 40, 48, 96, 576]（具体值可能根据模型参数有变化）
        # 我们使用后三个特征图
        
        # 确保我们有足够的特征层
        assert len(in_channels) >= 3, f"需要至少3个特征层，但只有{len(in_channels)}"
        
        # 动态选择三个特征层 (浅、中、深)
        # 原来假设索引值固定为2,3,4，现在动态调整
        if len(in_channels) >= 5:
            self.c3_idx = len(in_channels) - 3  # 倒数第三个特征层
            self.c4_idx = len(in_channels) - 2  # 倒数第二个特征层
            self.c5_idx = len(in_channels) - 1  # 最后一个特征层
        else:
            # 如果特征层较少，则使用所有可用层
            self.c3_idx = 0
            self.c4_idx = 1
            self.c5_idx = 2
        
        # 获取通道数 - 存储为实例变量，以便在forward中动态更新
        self.c3_channels = in_channels[self.c3_idx]
        self.c4_channels = in_channels[self.c4_idx]
        self.c5_channels = in_channels[self.c5_idx]
        
        # 定义各层的输出通道数
        self.p5_channels = 512
        self.p4_channels = 256
        self.p3_channels = 128
        
        # 为了处理特征通道不匹配的情况，使用动态适配层
        self.create_adaptation_layers()
        
        # 创建FPN卷积层
        self.create_fpn_layers()
    
    def create_adaptation_layers(self):
        """创建适配层，用于处理输入特征通道不匹配的情况"""
        # 创建空的适配层列表
        self.adapt_layers = nn.ModuleList([
            nn.Conv2d(self.c5_channels, self.p5_channels, kernel_size=1),  # C5 -> P5
            nn.Conv2d(self.c4_channels, self.p4_channels, kernel_size=1),  # C4 -> P4
            nn.Conv2d(self.c3_channels, self.p3_channels, kernel_size=1)   # C3 -> P3
        ])
        
        # FPN卷积，处理混合特征
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.p5_channels, self.p5_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.p5_channels),
                nn.LeakyReLU(0.1)
            ),
            nn.Sequential(
                nn.Conv2d(self.p4_channels, self.p4_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.p4_channels),
                nn.LeakyReLU(0.1)
            ),
            nn.Sequential(
                nn.Conv2d(self.p3_channels, self.p3_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.p3_channels),
                nn.LeakyReLU(0.1)
            )
        ])
        
        # 添加通道转换卷积，用于P5->P4和P4->P3的特征融合
        self.p5_to_p4 = nn.Conv2d(self.p5_channels, self.p4_channels, kernel_size=1)
        self.p4_to_p3 = nn.Conv2d(self.p4_channels, self.p3_channels, kernel_size=1)
    
    def create_fpn_layers(self):
        """创建FPN层，只有在需要时才调用，用于重新初始化层"""
        pass  # 所有层已经在create_adaptation_layers中创建
    
    def update_layers_if_needed(self, c3, c4, c5):
        """如果输入特征的通道与预期不符，则更新相应的层"""
        # 保存反向传播路径
        all_created_layers = []
        
        # 检查C5通道是否匹配
        if c5.shape[1] != self.c5_channels:
            old_c5_channels = self.c5_channels
            self.c5_channels = c5.shape[1]
            # 创建新层，而不是修改旧层，避免inplace操作
            new_layer = nn.Conv2d(self.c5_channels, self.p5_channels, kernel_size=1).to(c5.device)
            self.adapt_layers[0] = new_layer
            all_created_layers.append(new_layer)
        
        # 检查C4通道是否匹配
        if c4.shape[1] != self.c4_channels:
            old_c4_channels = self.c4_channels
            self.c4_channels = c4.shape[1]
            # 创建新层，而不是修改旧层
            new_layer = nn.Conv2d(self.c4_channels, self.p4_channels, kernel_size=1).to(c4.device)
            self.adapt_layers[1] = new_layer
            all_created_layers.append(new_layer)
        
        # 检查C3通道是否匹配
        if c3.shape[1] != self.c3_channels:
            old_c3_channels = self.c3_channels
            self.c3_channels = c3.shape[1]
            # 创建新层，而不是修改旧层
            new_layer = nn.Conv2d(self.c3_channels, self.p3_channels, kernel_size=1).to(c3.device)
            self.adapt_layers[2] = new_layer
            all_created_layers.append(new_layer)
        
        # 初始化新创建层的权重
        for layer in all_created_layers:
            nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        
        return self.adapt_layers
    
    def forward(self, features):
        """
        前向传播
        
        参数:
            features: 骨干网络的特征列表，从浅层到深层
        
        返回:
            fpn_outputs: 经过FPN处理的特征列表 [P3, P4, P5]
        """
        # 创建特征列表的副本，避免对原始特征进行就地修改
        features_copy = [feature.clone() for feature in features]
        features = features_copy
        
        # 确保特征列表长度合适
        if len(features) <= self.c5_idx:
            # 如果特征数量不足，动态调整索引
            if len(features) >= 3:
                self.c3_idx = 0
                self.c4_idx = 1
                self.c5_idx = 2
            else:
                # 通过上采样或下采样创建足够的特征层
                features_extended = []
                if len(features) == 1:
                    # 从单一特征创建3个不同尺度的特征
                    base_feat = features[0]
                    small_feat = F.avg_pool2d(base_feat, kernel_size=2, stride=2)
                    large_feat = F.interpolate(base_feat, scale_factor=2, mode='nearest')
                    features_extended = [small_feat, base_feat, large_feat]
                elif len(features) == 2:
                    # 从两个特征创建第三个特征
                    features_extended = list(features)
                    base_feat = features[0]
                    new_feat = F.interpolate(base_feat, scale_factor=2, mode='nearest')
                    features_extended.append(new_feat)
                
                features = features_extended
                self.c3_idx = 0
                self.c4_idx = 1
                self.c5_idx = 2
        
        # 获取对应层的特征
        c3 = features[self.c3_idx]
        c4 = features[self.c4_idx]
        c5 = features[self.c5_idx]
        
        # 更新适配层（如果需要）
        adapt_layers = self.update_layers_if_needed(c3, c4, c5)
        
        # 自顶向下路径 - 先处理每个特征层
        p5 = adapt_layers[0](c5)
        p5 = self.fpn_convs[0](p5)
        
        p4_lateral = adapt_layers[1](c4)
        p3_lateral = adapt_layers[2](c3)
        
        # 上采样p5到p4的尺寸，并调整通道数
        p5_reduced = self.p5_to_p4(p5)
        p5_upsample = F.interpolate(p5_reduced, size=(c4.shape[2], c4.shape[3]), mode='nearest')
        p4 = p4_lateral + p5_upsample  # 加法不是就地操作
        p4 = self.fpn_convs[1](p4)
        
        # 上采样p4到p3的尺寸，并调整通道数
        p4_reduced = self.p4_to_p3(p4)
        p4_upsample = F.interpolate(p4_reduced, size=(c3.shape[2], c3.shape[3]), mode='nearest')
        p3 = p3_lateral + p4_upsample  # 加法不是就地操作
        p3 = self.fpn_convs[2](p3)
        
        return [p3, p4, p5]

class YOLOv11PredictionHead(nn.Module):
    """YOLO v11的预测头"""
    def __init__(self, in_channels, num_classes, num_anchors=3):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # 预测头
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels*2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(in_channels*2, num_anchors * (5 + num_classes), kernel_size=1)
        )
    
    def forward(self, x):
        return self.conv(x)