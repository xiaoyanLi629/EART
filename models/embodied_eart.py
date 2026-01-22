import torch
import torch.nn as nn
import torch.nn.functional as F
from model_structure.embodied_iiet import EmbodiedIIET
import math

class EmbodiedEART(nn.Module):
    """
    基于增强认知适应与检索转换理论(Enhanced Adaptive Recognition with Transfer)的无人机检测器-模块重排版本
    
    在EmbodiedIIET基础上，实现四个核心增强机制，按照正确的认知处理顺序排列:
    1. 元认知区分模块(MCG) - 在模拟不同角色时保持原始任务意识，确保目标一致性
    2. 透视反转模块(PIM) - 使系统能够从探测者视角转变为隐藏者视角
    3. 策略动机建模模块(SMMM) - 模拟和理解隐藏者的决策逻辑
    4. 反事实推理模块(CRM) - 生成和评估假设性隐藏场景
    5. 环境适应性评估模块(ESA) - 评估特定区域是否适合目标活动
    
    这些模块按照认知处理流程的正确顺序排列，先进行元认知处理，然后是视角转换，
    再到策略理解、反事实推理，最后是环境评估。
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
                 uncertainty_threshold=0.3,
                 identity_dim=256,
                 coherence_factor=0.8,
                 # 消融实验参数
                 use_mcg=True,   # 启用/禁用元认知模块
                 use_pim=True,   # 启用/禁用透视反转模块
                 use_smmm=True,  # 启用/禁用策略动机建模模块
                 use_crm=True,   # 启用/禁用反事实推理模块
                 use_esa=True):  # 启用/禁用环境适应性评估
        super().__init__()
        
        # 基础IIET检测器
        self.base_iiet = EmbodiedIIET(
            img_size=img_size,
            num_classes=num_classes,
            max_detections=max_detections,
            backbone=backbone,
            pretrained=pretrained,
            use_memory=use_memory,
            use_active_perception=use_active_perception,
            memory_size=memory_size,
            uncertainty_threshold=uncertainty_threshold,
            identity_dim=identity_dim,
            use_pim=use_pim,
            use_smmm=use_smmm,
            use_crm=use_crm
        )
        
        # 模块启用配置
        self.use_mcg = use_mcg   # 元认知区分
        self.use_pim = use_pim   # 透视反转
        self.use_smmm = use_smmm # 策略动机建模
        self.use_crm = use_crm   # 反事实推理
        self.use_esa = use_esa   # 环境适应性评估
        
        # 基本配置
        self.coherence_factor = coherence_factor
        self.identity_dim = identity_dim
        self.max_detections = max_detections
        self.feature_dim = 192  # 默认特征维度，应与基础模型保持一致
        
        # 1. 元认知区分模块 (MCG) - 新的顺序: 首先处理
        if self.use_mcg:
            # 元认知层 - 用于识别不同的检测困难类型
            self.metacognitive_layer = nn.Sequential(
                nn.Conv2d(self.feature_dim, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.ReLU()
            )
            
            # 身份冲突检测器 - 检测检测者和隐藏者身份之间的冲突
            self.identity_conflict_detector = nn.Sequential(
                nn.Linear(self.identity_dim * 2, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
            
            # 任务保持层 - 当执行隐藏者视角时保持检测任务的意识
            self.task_preservation = nn.Sequential(
                nn.Linear(128 + self.identity_dim, self.identity_dim),
                nn.LayerNorm(self.identity_dim),
                nn.ReLU()
            )

        # 2. 透视反转模块 (PIM) - 身份一致性增强
        if self.use_pim:
            # 身份一致性模块 - 连接不同时间点的身份表示
            self.identity_coherence = nn.Sequential(
                nn.Linear(self.identity_dim * 2, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, self.identity_dim),
                nn.LayerNorm(self.identity_dim)
            )
            
            # 一致性门控 - 控制新旧身份的混合程度
            self.coherence_gate = nn.Sequential(
                nn.Linear(self.identity_dim * 2, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
        
        # 3. 策略动机建模模块 (SMMM)
        # 在基础IIET模型中已包含，这里保留接口以便后续扩展
        
        # 4. 反事实推理模块 (CRM)
        # 在基础IIET模型中已包含，这里保留接口以便后续扩展
        
        # 5. 环境适应性评估模块 (ESA)
        if self.use_esa:
            # 环境特征提取
            self.environment_feature_extractor = nn.Sequential(
                nn.Conv2d(self.feature_dim, self.feature_dim//2, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.feature_dim//2),
                nn.ReLU(),
                nn.Conv2d(self.feature_dim//2, self.feature_dim//4, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.feature_dim//4),
                nn.ReLU(),
            )
            
            # 地形分析器 - 评估地形特征
            self.terrain_analyzer = nn.Sequential(
                nn.Conv2d(self.feature_dim//4, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU()
            )
            
            # 遮蔽评估器 - 评估遮蔽和隐蔽性
            self.concealment_analyzer = nn.Sequential(
                nn.Conv2d(self.feature_dim//4, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU()
            )
            
            # 可达性评估器 - 评估区域可达性
            self.accessibility_analyzer = nn.Sequential(
                nn.Conv2d(self.feature_dim//4, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU()
            )
            
            # 适宜性融合 - 融合多种适宜性因素
            self.suitability_fusion = nn.Conv2d(32*3, 1, kernel_size=1)
            
            # 候选区域生成 - 生成适宜区域建议
            self.region_proposal = nn.Sequential(
                nn.Conv2d(self.feature_dim//4 + 1, self.feature_dim//8, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.feature_dim//8),
                nn.ReLU(),
                nn.Conv2d(self.feature_dim//8, max_detections*5, kernel_size=1)  # 每个区域: x, y, w, h, score
            )
            
    def forward(self, x, metadata=None, memory_state=None, training=False, prev_identities=None):
        """
        前向传播 - 按照认知处理的正确顺序排列模块
        
        参数:
            x: 输入图像 [B, C, H, W]
            metadata: 元数据 [B, metadata_dim]
            memory_state: 记忆状态 (如果使用记忆)
            training: 是否处于训练模式
            prev_identities: 可选的上一帧身份表示，用于身份一致性
            
        返回:
            包含检测结果、适应性评估结果和辅助输出的字典
        """
        batch_size = x.shape[0]
        
        # 1. 从基础IIET检测器获取特征和初步检测结果
        base_result = self.base_iiet(x, metadata, memory_state, training)
        
        # 获取基础检测结果
        base_detections = base_result['detections']
        new_memory_state = base_result.get('memory_state', None)
        
        # 获取身份表示
        detector_identity = base_result.get('detector_identity')
        concealer_identity = base_result.get('concealer_identity')
        identity_gate = base_result.get('identity_gate')
        uncertainty_map = base_result.get('uncertainty')

        # 获取或生成transformed_features
        if 'transformed_features' in base_result:
            transformed_features = base_result['transformed_features']
        else:
            # 调用基础模型的特征提取函数
            transformed_features = self.base_iiet.base_embodied_adv.base_embodied._extract_visual_features(x)
        
        # 确保transformed_features是4D张量 [B, C, H, W]
        if transformed_features.dim() == 2:  # 如果是 [B, C*H*W] 形状
            batch_size = transformed_features.size(0)
            # 假设这是一个展平的特征图，重塑为 [B, C, H, W]
            # 这里我们假设特征维度是self.feature_dim，并使用14x14的特征图尺寸（ViT的典型输出）
            transformed_features = transformed_features.view(batch_size, self.feature_dim, 14, 14)
        
        # 如果没有获取到特定字段，使用默认值
        if detector_identity is None:
            detector_identity = torch.zeros(batch_size, self.identity_dim, device=x.device)
        if concealer_identity is None:
            concealer_identity = torch.zeros(batch_size, self.identity_dim, device=x.device)
        if identity_gate is None:
            identity_gate = torch.ones(batch_size, 1, device=x.device) * 0.5
        
        # 初始化结果变量
        enhanced_concealer_identity = concealer_identity
        identity_conflict = None
        coherence_weight = None
        suitability_map = None
        cultivation_proposals = None
        
        # 处理流程 - 按照认知处理的顺序:
        # 1. 元认知区分 -> 2. 身份一致性 -> 3. 环境适应性评估
        
        # 1. 元认知区分模块 (MCG) - 首先处理，确保目标一致性
        if self.use_mcg:
            # 提取元认知特征
            metacognitive_features = self.metacognitive_layer(transformed_features)
            
            # 检测身份冲突 - 检测身份之间的不一致性
            identity_pairs = torch.cat([detector_identity, concealer_identity], dim=1)
            identity_conflict = self.identity_conflict_detector(identity_pairs)
            
            # 任务保持 - 增强隐藏者身份，同时保持对检测任务的意识
            # 这是元认知增强的关键步骤
            concealer_task_combined = torch.cat([metacognitive_features, concealer_identity], dim=1)
            enhanced_concealer_identity = self.task_preservation(concealer_task_combined)
        
        # 2. 透视反转模块 (PIM) - 身份一致性增强
        if self.use_pim and prev_identities is not None:
            # 获取上一帧的身份表示
            prev_detector_identity = prev_identities.get('detector_identity')
            prev_concealer_identity = prev_identities.get('concealer_identity')
            
            # 确保上一帧的身份表示存在
            if prev_detector_identity is not None and prev_concealer_identity is not None:
                # 检测者身份的时间一致性
                detector_pairs = torch.cat([detector_identity, prev_detector_identity], dim=1)
                coherence_weight = self.coherence_gate(detector_pairs)
                
                # 应用一致性增强 - 混合当前和先前的身份
                # coherence_factor控制时间一致性的强度
                coherence_enhanced_detector = self.identity_coherence(detector_pairs)
                detector_identity = self.coherence_factor * coherence_enhanced_detector + (1 - self.coherence_factor) * detector_identity
                
                # 对隐藏者身份应用相同的过程
                concealer_pairs = torch.cat([enhanced_concealer_identity, prev_concealer_identity], dim=1)
                concealer_coherence_weight = self.coherence_gate(concealer_pairs)
                
                coherence_enhanced_concealer = self.identity_coherence(concealer_pairs)
                enhanced_concealer_identity = self.coherence_factor * coherence_enhanced_concealer + (1 - self.coherence_factor) * enhanced_concealer_identity
        
        # 3. 环境适应性评估模块 (ESA) - 最后处理，评估环境特征和生成区域提案
        if self.use_esa:
            # 提取环境特征
            env_features = self.environment_feature_extractor(transformed_features)
            
            # 分析地形适宜性
            terrain_features = self.terrain_analyzer(env_features)
            
            # 分析隐蔽性
            concealment_features = self.concealment_analyzer(env_features)
            
            # 分析可达性
            accessibility_features = self.accessibility_analyzer(env_features)
            
            # 融合适宜性因素
            suitability_features = torch.cat([
                terrain_features, concealment_features, accessibility_features
            ], dim=1)
            
            # 生成适宜性图
            suitability_map = torch.sigmoid(self.suitability_fusion(suitability_features))
            
            # 结合环境特征和适宜性，生成区域提案
            if training:
                proposal_features = torch.cat([env_features, suitability_map], dim=1)
                raw_proposals = self.region_proposal(proposal_features)
                
                # 重塑为[B, max_detections, 5]格式
                raw_proposals = raw_proposals.view(batch_size, self.max_detections, 5, raw_proposals.size(2), raw_proposals.size(3))
                
                # 使用全局平均池化获取每个提案的坐标和置信度
                pooled_proposals = F.adaptive_avg_pool2d(raw_proposals.view(batch_size * self.max_detections, 5, raw_proposals.size(3), raw_proposals.size(4)), 1)
                cultivation_proposals = pooled_proposals.view(batch_size, self.max_detections, 5)
                
                # 应用sigmoid使值在[0,1]范围内
                cultivation_proposals = torch.sigmoid(cultivation_proposals)
            else:
                # 创建空的候选区域
                cultivation_proposals = torch.zeros(batch_size, self.max_detections, 5, device=x.device)
        
        # 最终检测结果 - 结合元认知和基础检测
        if self.use_mcg:
            # 根据身份门控平衡检测者和隐藏者的贡献
            final_identities = identity_gate * detector_identity + (1 - identity_gate) * enhanced_concealer_identity
            
            # 确保元认知表示影响最终检测 (实际应用中可能需要更复杂的融合)
            # 这里我们简单使用基础检测，在实际实现中可能需要更复杂的融合策略
            final_detections = base_detections
        else:
            final_identities = identity_gate * detector_identity + (1 - identity_gate) * concealer_identity
            final_detections = base_detections
            
        # 准备返回结果
        result = {
            'detections': final_detections,
            'memory_state': new_memory_state,
            'uncertainty': uncertainty_map,
            'detector_identity': detector_identity, 
            'concealer_identity': concealer_identity,
            'enhanced_concealer_identity': enhanced_concealer_identity if self.use_mcg else None,
            'identity_gate': identity_gate,
            'coherence_weight': coherence_weight if self.use_pim else None,
            'identity_conflict': identity_conflict if self.use_mcg else None,
            'suitability_map': suitability_map,
            'cultivation_proposals': cultivation_proposals,
            'transformed_features': transformed_features  # 添加变换后的特征，以便可视化和分析
        }
        
        # 将基础IIET模型的其它输出合并到结果中
        for key, value in base_result.items():
            if key not in result:
                result[key] = value
        
        # 添加热力图信息
        heatmaps = {}
        
        # 1. 添加注意力热力图
        if hasattr(self.base_iiet, 'attention_weights'):
            heatmaps['attention_weights'] = self.base_iiet.attention_weights
        
        # 如果存在身份门控值，添加为热力图
        if identity_gate is not None:
            # 扩展为空间热图
            identity_gate_map = identity_gate.view(batch_size, 1, 1, 1)
            identity_gate_map = identity_gate_map.expand(-1, 1, transformed_features.shape[2], transformed_features.shape[3])
            heatmaps['identity_gate_attention'] = identity_gate_map
        
        # 2. 添加记忆热力图
        if new_memory_state is not None:
            try:
                # 获取记忆状态的形状
                mem_shape = new_memory_state.shape
                
                # 创建记忆特征热力图
                if len(mem_shape) == 3:  # [B, memory_size, feature_dim]
                    # 转换记忆状态为有效的热力图格式
                    # 方法1：取平均值生成单通道热力图
                    memory_avg = torch.mean(new_memory_state, dim=2)  # [B, memory_size]
                    memory_heatmap = memory_avg.unsqueeze(1)  # [B, 1, memory_size]
                    
                    # 重塑为2D热力图
                    mem_size = memory_heatmap.size(2)
                    side = int(math.sqrt(mem_size) + 0.5)  # 四舍五入到最接近的平方数
                    
                    # 如果记忆大小不是完美平方数，填充它
                    padded_size = side * side
                    if mem_size < padded_size:
                        padding = torch.zeros(batch_size, 1, padded_size - mem_size, device=memory_heatmap.device)
                        memory_heatmap = torch.cat([memory_heatmap, padding], dim=2)
                    
                    # 重塑为2D热力图 [B, 1, side, side]
                    memory_map = memory_heatmap.view(batch_size, 1, side, side)
                    
                    # 上采样到特征图大小
                    if hasattr(transformed_features, 'shape') and len(transformed_features.shape) >= 3:
                        h, w = transformed_features.shape[2], transformed_features.shape[3]
                        memory_map = F.interpolate(memory_map, size=(h, w), mode='bilinear', align_corners=False)
                    
                    heatmaps['memory_state_heatmap'] = memory_map
                    
                    # 方法2：将每个记忆单元单独作为通道
                    memory_channels = new_memory_state[:, :min(8, mem_shape[1]), :]  # 最多取前8个记忆单元
                    memory_channels = torch.mean(memory_channels, dim=2).unsqueeze(2).unsqueeze(3)  # [B, 8, 1, 1]
                    
                    if hasattr(transformed_features, 'shape') and len(transformed_features.shape) >= 3:
                        h, w = transformed_features.shape[2], transformed_features.shape[3]
                        memory_channels_map = memory_channels.expand(-1, -1, h, w)
                        heatmaps['memory_channels'] = memory_channels_map
                
                # 方法3：使用首个记忆单元创建热力图（通常最新的记忆）
                first_memory = new_memory_state[:, 0, :]  # [B, feature_dim]
                first_memory = first_memory.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, feature_dim]
                
                # 重塑为2D热力图
                feat_dim = first_memory.size(3)
                feat_side = int(math.sqrt(feat_dim) + 0.5)
                
                # 确保维度是平方数
                padded_feat_size = feat_side * feat_side
                if feat_dim < padded_feat_size:
                    padding = torch.zeros(batch_size, 1, 1, padded_feat_size - feat_dim, device=first_memory.device)
                    first_memory = torch.cat([first_memory, padding], dim=3)
                
                # 重塑为2D热力图
                first_memory_map = first_memory.view(batch_size, 1, feat_side, feat_side)
                
                # 上采样到特征图大小
                if hasattr(transformed_features, 'shape') and len(transformed_features.shape) >= 3:
                    h, w = transformed_features.shape[2], transformed_features.shape[3]
                    first_memory_map = F.interpolate(first_memory_map, size=(h, w), mode='bilinear', align_corners=False)
                
                heatmaps['first_memory_heatmap'] = first_memory_map
                
                # 添加作为记忆注意力的额外热力图
                if hasattr(self.base_iiet, 'memory_attention') and self.base_iiet.memory_attention is not None:
                    heatmaps['memory_attention'] = self.base_iiet.memory_attention
                
                # 定义一个简单的网络层生成记忆热力图
                if not hasattr(self, 'memory_to_heatmap'):
                    # 创建记忆->热力图投影层
                    self.memory_to_heatmap = nn.Sequential(
                        nn.Linear(self.feature_dim, 64),
                        nn.ReLU(),
                        nn.Linear(64, 16),
                        nn.Sigmoid()
                    ).to(new_memory_state.device)
                
                # 处理一个记忆单元，生成热力图
                latest_memory = new_memory_state[:, 0, :]  # [B, feature_dim]
                memory_vis = self.memory_to_heatmap(latest_memory)  # [B, 16]
                
                # 重塑为方形热力图
                memory_vis = memory_vis.view(batch_size, 1, 4, 4)  # [B, 1, 4, 4]
                
                # 上采样到特征图大小
                if hasattr(transformed_features, 'shape') and len(transformed_features.shape) >= 3:
                    h, w = transformed_features.shape[2], transformed_features.shape[3]
                    memory_vis = F.interpolate(memory_vis, size=(h, w), mode='bilinear', align_corners=False)
                
                heatmaps['memory_visualization'] = memory_vis
                
            except Exception as e:
                # 如果出现错误，使用基本的方法创建热力图
                print(f"记忆热力图生成错误: {e}")
                # 创建基本热力图
                memory_basic = torch.ones(batch_size, 1, 
                                        transformed_features.shape[2], 
                                        transformed_features.shape[3], 
                                        device=new_memory_state.device) * 0.5
                heatmaps['memory_basic_heatmap'] = memory_basic
        
        # 3. 添加元认知热力图
        if self.use_mcg and identity_conflict is not None:
            # 扩展冲突得分为热力图
            conflict_map = identity_conflict.view(batch_size, 1, 1, 1)
            if hasattr(transformed_features, 'shape') and len(transformed_features.shape) >= 3:
                conflict_map = conflict_map.expand(batch_size, 1, transformed_features.shape[2], transformed_features.shape[3])
            heatmaps['metacognitive_conflict'] = conflict_map
        
        # 4. 添加环境适应性热力图
        if self.use_esa and suitability_map is not None:
            heatmaps['environment_suitability'] = suitability_map
            
            # 如果有地形、遮蔽和可达性分析结果，也添加它们
            if hasattr(self, 'terrain_analyzer') and 'env_features' in locals():
                env_features = locals()['env_features']
                terrain_features = self.terrain_analyzer(env_features)
                concealment_features = self.concealment_analyzer(env_features)
                accessibility_features = self.accessibility_analyzer(env_features)
                
                # 取平均生成单通道热力图
                terrain_heatmap = terrain_features.mean(dim=1, keepdim=True)
                concealment_heatmap = concealment_features.mean(dim=1, keepdim=True)
                accessibility_heatmap = accessibility_features.mean(dim=1, keepdim=True)
                
                heatmaps['terrain_suitability'] = torch.sigmoid(terrain_heatmap)
                heatmaps['concealment_suitability'] = torch.sigmoid(concealment_heatmap)
                heatmaps['accessibility_suitability'] = torch.sigmoid(accessibility_heatmap)
        
        # 5. 从基础IIET模型获取热力图 (如果有)
        if 'heatmaps' in base_result and base_result['heatmaps'] is not None:
            for k, v in base_result['heatmaps'].items():
                if k not in heatmaps:
                    heatmaps[k] = v
        
        # 将热力图添加到结果中
        result['heatmaps'] = heatmaps
        
        return result