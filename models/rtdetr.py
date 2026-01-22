import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchvision.models as models

class RTDETRDroneDetector(nn.Module):
    """
    RT-DETR (Real-Time DEtection TRansformer)目标检测器
    
    实时版本的DETR，针对无人机等资源受限设备优化
    """
    def __init__(self, img_size=640, num_classes=1, max_detections=20, pretrained=True):
        super().__init__()
        self.img_size = img_size
        self.max_detections = max_detections
        self.num_classes = num_classes
        
        # 使用ResNet-50作为骨干网络
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # 移除最后的池化和全连接层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # 特征维度
        self.hidden_dim = 256
        
        # 特征映射投影
        self.input_proj = nn.Conv2d(2048, self.hidden_dim, kernel_size=1)
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.hidden_dim, 20, 20))
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim, 
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        
        # Transformer解码器
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim, 
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            activation='relu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)
        
        # 对象查询
        self.query_embed = nn.Embedding(max_detections, self.hidden_dim)
        
        # 输出预测头
        self.class_embed = nn.Linear(self.hidden_dim, num_classes + 1)  # +1 for background
        self.bbox_embed = MLP(self.hidden_dim, self.hidden_dim, 4, 3)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        # 初始化Transformer
        for p in self.transformer_encoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.transformer_decoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        # 初始化预测头
        nn.init.xavier_uniform_(self.class_embed.weight)
        nn.init.constant_(self.class_embed.bias, 0)
        
        # 初始化位置编码
        nn.init.normal_(self.pos_embedding, 0, 0.02)
        
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入图像张量 [B, C, H, W]
            
        返回:
            检测结果, 形状为 [B, max_detections, 5] (x_center, y_center, width, height, conf)
        """
        batch_size = x.shape[0]
        
        # 提取特征
        features = self.backbone(x)
        features = self.input_proj(features)
        
        # 调整位置编码大小以匹配特征图
        h, w = features.shape[-2:]
        pos_embed = F.interpolate(self.pos_embedding, size=(h, w), mode='bicubic', align_corners=False)
        
        # 添加位置编码
        features_with_pos = features + pos_embed
        
        # 将特征图重塑为序列 [B, H*W, hidden_dim]
        features_flatten = features_with_pos.flatten(2).permute(0, 2, 1)
        
        # Transformer编码器
        memory = self.transformer_encoder(features_flatten)
        
        # 生成查询嵌入
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(batch_size, 1, 1)
        
        # Transformer解码器
        tgt = torch.zeros_like(query_embed)
        decoder_output = self.transformer_decoder(tgt, memory)
        
        # 预测类别和边界框
        outputs_class = self.class_embed(decoder_output)
        outputs_bbox = self.bbox_embed(decoder_output).sigmoid()  # [0,1]范围
        
        # 获取置信度分数（类别概率的最大值）
        probs = F.softmax(outputs_class, -1)
        scores, _ = probs.max(-1)
        
        # 组装最终检测结果 [B, max_detections, 5] (x_center, y_center, width, height, conf)
        detections = torch.cat([outputs_bbox, scores.unsqueeze(-1)], dim=-1)
        
        return detections

class MLP(nn.Module):
    """简单的多层感知机，用于RT-DETR中的边界框预测"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
    
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x