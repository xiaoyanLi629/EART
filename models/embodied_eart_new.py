import torch
import torch.nn as nn
import torch.nn.functional as F
from model_structure.embodied_adv import EmbodiedAdvancedDetector

class EmbodiedEART(nn.Module):
    """
    基于环境适应性推理理论(EART)的无人机检测器
    
    在EmbodiedAdvanced基础上，实现了EART的三个核心认知机制:
    1. 透视反转模块 (PIM) - 使系统能够从探测者视角转变为隐藏者视角
    2. 策略动机建模模块 (SMMM) - 模拟和理解隐藏者的决策逻辑
    
    消融实验功能：
    - 通过use_pim, use_smmm, use_crm参数可以单独控制每个模块的启用/禁用
    - 当某个模块被禁用时，相关参数不会被加载，确保参数计数准确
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
                 identity_dim=256,  # 增加身份维度从128到256
                 # 消融实验参数
                 use_mcg=True,   # 启用/禁用元认知模块
                 use_esa=True,  # 启用/禁用环境适应性评估
                 use_pim=True,   # 启用/禁用透视反转模块
                 use_smmm=True,  # 启用/禁用策略动机建模模块
                 use_crm=True,  # 启用/禁用反事实推理模块
                 use_ossicilation=True,  # 启用/禁用震荡模块
                 coherence_factor=0.5):  # 启用/禁用反事实推理模块
        super().__init__()
        
        # 基础先进具身智能检测器
        self.base_embodied_adv = EmbodiedAdvancedDetector(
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
        self.feature_dim = self.base_embodied_adv.feature_dim
        self.max_detections = max_detections
        self.identity_dim = identity_dim
        self.coherence_factor = coherence_factor
        
        # 消融实验配置
        self.use_pim = use_pim
        self.use_smmm = use_smmm
        self.use_crm = use_crm
        
        self.use_mcg = use_mcg
        self.use_esa = use_esa
        self.use_ossicilation = use_ossicilation
        # 创建fused_dim变量，用于PIM模块
        fused_dim = self.feature_dim * 2

        # 1. 元认知模块 (MCG)
        if self.use_mcg:
            self.mcg_module = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, identity_dim),
                nn.ReLU(),
                nn.Linear(identity_dim, 1),
                nn.Sigmoid()  # 添加Sigmoid激活函数确保输出在0到1之间
            )
        
        # 2. 透视反转模块 (PIM)
        if self.use_pim:
            residual_blocks = []
            for _ in range(1):
                block = nn.Sequential(
                    nn.Linear(identity_dim, identity_dim * 2),
                    nn.LayerNorm(identity_dim * 2),
                    nn.ReLU(),
                    nn.Linear(identity_dim * 2, identity_dim),
                    nn.LayerNorm(identity_dim),
                )
                residual_blocks.append(block)
            
            self.residual_blocks = nn.ModuleList(residual_blocks)
            
            # 身份嵌入层 - 修正输入维度，从fused_dim改为feature_dim
            self.identity_embedding = nn.Linear(self.feature_dim, identity_dim)
            self.identity_embedding_out = nn.Linear(identity_dim, identity_dim)
            
            # 添加FiLM投影器 - 将identity_dim转换为feature_dim
            self.film_projector = nn.Linear(identity_dim, self.feature_dim)
            # 初始化为恒等变换
            nn.init.ones_(self.film_projector.weight)
            nn.init.zeros_(self.film_projector.bias)
            
            # 不确定性门控 - 增加输出维度
            self.uncertainty_gate = nn.Sequential(
                nn.Linear(identity_dim, identity_dim * 2),
                nn.LayerNorm(identity_dim * 2),
                nn.ReLU(),
                nn.Linear(identity_dim * 2, 1)  # 将输出维度改为1，这样就能直接得到batch_size x 1的输出
            )
            self.pim_conversion = nn.Linear(self.feature_dim, self.max_detections*4)
    
        # 3. 策略动机建模模块 (SMMM)
        if self.use_smmm:
            self.smmm_module = EmbodiedAdvancedDetector(
                img_size=img_size,
                num_classes=num_classes,
                max_detections=max_detections,
                backbone=backbone,
                pretrained=pretrained,
                use_memory=use_memory,
                use_active_perception=use_active_perception,
                memory_size=memory_size
                )
        # 4. 震荡模块 (OSSICILATION)
        if self.use_ossicilation:
            self.ossicilation_module = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.max_detections*4, 1),
                nn.Sigmoid()
            )
    
    def perspective_transform(self, identity_features):
        """
        透视转换：将身份特征转换为FiLM参数
        
        参数:
            identity_features: 身份特征 [B, identity_dim]
            
        返回:
            film_params: FiLM参数 [B, feature_dim*2]
        """
        # 如果使用PIM模块
        if self.use_pim and hasattr(self, 'identity_embedding'):
            # 创建适合feature_dim维度的FiLM参数
            batch_size = identity_features.shape[0]
            
            # 生成gamma (特征乘法)
            gamma = self.film_projector(identity_features)
            
            # 生成beta (特征加法)，初始设为零
            beta = torch.zeros(batch_size, self.feature_dim, device=identity_features.device)
            
            # 连接gamma和beta
            film_params = torch.cat([gamma, beta], dim=1)
            return film_params
        else:
            # 消融实验模式，返回默认值
            batch_size = identity_features.shape[0]
            # 创建默认的FiLM参数（gamma=1, beta=0）
            gamma = torch.ones(batch_size, self.feature_dim, device=identity_features.device)
            beta = torch.zeros(batch_size, self.feature_dim, device=identity_features.device)
            return torch.cat([gamma, beta], dim=1)
    
    def forward(self, x, metadata=None, memory_state=None, targets=None, training=False):
        """
        前向传播
        
        参数:
            x: 输入图像 [B, C, H, W]
            metadata: 元数据 [B, metadata_dim]
            memory_state: 记忆状态 (如果使用记忆)
            training: 是否处于训练模式
            
        返回:
            包含检测结果和辅助输出的字典
        """
        batch_size = x.shape[0]

        # targets are the bounding boxes with shape [B, 20, 5], 5 is [x1, y1, x2, y2, cls]
        x_copy = x.clone()
        if targets is not None:
            for i in range(targets.shape[0]):
                for j in range(targets.shape[1]):
                    x1, y1, w, h, cls = targets[i, j]
                    # 将比例转换为像素坐标
                    img_h, img_w = x.shape[2], x.shape[3]
                    # 计算边界框的左上角和右下角坐标
                    x1_pixel = int((x1 - w/2) * img_w)  # 左上角x坐标
                    y1_pixel = int((y1 - h/2) * img_h)  # 左上角y坐标
                    x2_pixel = int((x1 + w/2) * img_w)  # 右下角x坐标
                    y2_pixel = int((y1 + h/2) * img_h)  # 右下角y坐标
                    # 确保坐标在有效范围内
                    x1_pixel = max(0, x1_pixel)
                    y1_pixel = max(0, y1_pixel)
                    x2_pixel = min(img_w, x2_pixel)
                    y2_pixel = min(img_h, y2_pixel)
                    # 将边界框区域置零
                    x_copy[i, :, y1_pixel:y2_pixel, x1_pixel:x2_pixel] = 0

        # 1. 从基础检测器获取特征和初步检测结果
        base_features = self.base_embodied_adv.base_embodied._extract_visual_features(x)
        base_result = self.base_embodied_adv(x, metadata, memory_state)
        
        # 获取基础检测结果
        base_detections = base_result['detections']
        new_memory_state = base_result.get('memory_state', None)
        next_action = base_result.get('next_action', None)
        uncertainty_map = base_result.get('uncertainty', None)
        
        # 保证 uncertainty_map 不为 None
        if uncertainty_map is None:
            # 以 base_features 的空间尺寸生成全零不确定性图
            uncertainty_map = torch.zeros(batch_size, 1, base_features.shape[2], base_features.shape[3], device=x.device)
        
        # 初始化要返回的变量，设置默认值
        identity_gate = torch.zeros(batch_size, 1, device=x.device)
        detector_identity = torch.zeros(batch_size, self.identity_dim, device=x.device)
        concealer_identity = torch.zeros(batch_size, self.identity_dim, device=x.device)
        mixed_identity = torch.zeros(batch_size, self.identity_dim, device=x.device)
        
        # 初始状态：使用原始特征
        current_features = base_features.clone()
        global_features = F.adaptive_avg_pool2d(base_features, 1).squeeze(-1).squeeze(-1)
        current_global_features = global_features.clone()
        
        # 初始化其他变量用于返回
        belief_nodes = torch.zeros(batch_size, 18, 96, device=x.device)  # 更新维度
        constraint_nodes = torch.zeros(batch_size, 12, 96, device=x.device)  # 更新维度
        utility_nodes = torch.zeros(batch_size, 6, 96, device=x.device)  # 更新维度
        
        mu = torch.zeros(batch_size, 96, device=x.device)  # 从64更新到96
        logvar = torch.zeros(batch_size, 96, device=x.device)  # 从64更新到96
        counterfactual_features = None
        counterfactual_realism = torch.zeros(batch_size, 1, device=x.device)
        
        epistemic_uncertainty = torch.zeros(batch_size, 1, device=x.device)
        aleatoric_uncertainty = torch.zeros(batch_size, 1, device=x.device)
        total_uncertainty = uncertainty_map if uncertainty_map is not None else torch.zeros(batch_size, 1, 1, 1, device=x.device)
        
        # 1. 元认知模块 (MCG)
        if self.use_mcg:
            mcg_coherence_factor = self.mcg_module(x)
            self.coherence_factor = mcg_coherence_factor
            self.coherence_factor = self.coherence_factor.unsqueeze(-1)
        # 2. 透视反转模块 (PIM) - 第一步
        if self.use_pim and hasattr(self, 'identity_embedding'):
            # 从当前特征中提取身份
            detector_identity = self.identity_embedding(current_global_features)
            
            # 应用残差块增强特征
            if hasattr(self, 'residual_blocks'):
                x_pim = detector_identity
                for block in self.residual_blocks:
                    res = block(x_pim)
                    x_pim = x_pim + res  # 残差连接
                detector_identity = x_pim
            
            # 输出层投影
            if hasattr(self, 'identity_embedding_out'):
                detector_identity = self.identity_embedding_out(detector_identity)
            
            # 创建隐藏者身份 - 通过转换检测者身份
            identity_gate = torch.sigmoid(self.uncertainty_gate(detector_identity))
            
            # 身份转换后得到隐藏者身份
            concealer_identity = detector_identity * (-1.0)  # 简单的反向映射作为示例
            
            # 混合身份 - 根据不确定性门控值
            mixed_identity = identity_gate * detector_identity + (1 - identity_gate) * concealer_identity
            
            # 应用透视转换 (使用FiLM)
            film_params = self.perspective_transform(mixed_identity)
            gamma, beta = torch.chunk(film_params, 2, dim=1)
            
            # 重塑FiLM参数以匹配特征图
            gamma = gamma.view(batch_size, -1, 1, 1)
            beta = beta.view(batch_size, -1, 1, 1)
            
            # 应用FiLM变换 - 更新当前特征
            current_features = gamma * current_features + beta
            
            # 更新全局特征
            current_global_features = F.adaptive_avg_pool2d(current_features, 1).squeeze(-1).squeeze(-1)
            pim_features = self.pim_conversion(current_global_features)

        # 3. 策略动机建模 (SMMM) - 第二步，使用PIM转换后的特征
        if self.use_smmm:
            smmm_result = self.smmm_module(x_copy, metadata, memory_state)
            smmm_features = smmm_result['detections']
        
        # 4. 震荡模块 (OSSICILATION)
        if self.use_ossicilation:
            ossicilation_ratio = self.ossicilation_module(base_detections[:, :, :4])
            ossicilation_ratio = ossicilation_ratio.unsqueeze(-1)
        
        # 5. 增强检测 - 使用最终特征生成检测结果
        pim_features = pim_features.view(batch_size, -1, 4)
        final_detections = base_detections
        if self.use_smmm:
            final_detections = self.coherence_factor * final_detections + (1 - self.coherence_factor) * smmm_features
        if self.use_ossicilation:
            final_detections = final_detections * ossicilation_ratio + (1-ossicilation_ratio) * base_detections

        # 用检测置信度生成空间 heatmap，反映每个位置为罂粟的概率
        H, W = base_features.shape[2], base_features.shape[3]
        heatmap = torch.zeros(batch_size, 1, H, W, device=x.device)
        detections = final_detections  # [B, N, 5]
        for b in range(batch_size):
            for n in range(detections.shape[1]):
                x_c, y_c, w, h, conf = detections[b, n]
                if conf > 0.1:  # 只考虑有一定置信度的框
                    cx = int(x_c.item() * W)
                    cy = int(y_c.item() * H)
                    ww = max(1, int(w.item() * W / 2))
                    hh = max(1, int(h.item() * H / 2))
                    x1 = max(0, cx - ww)
                    x2 = min(W, cx + ww)
                    y1 = max(0, cy - hh)
                    y2 = min(H, cy + hh)
                    heatmap[b, 0, y1:y2, x1:x2] += conf.item()
        # 归一化到0-1
        heatmap = torch.clamp(heatmap, 0, 1)
        uncertainty_map = heatmap

        # 组织 heatmaps 字典，便于外部自动保存
        heatmaps = {}
        heatmaps['base_features'] = base_features
        if uncertainty_map is not None:
            heatmaps['uncertainty'] = uncertainty_map
        if new_memory_state is not None:
            heatmaps['memory_state'] = new_memory_state
        # 你可以根据需要添加更多特征

        return {
            'detections': final_detections,
            'memory_state': new_memory_state,
            'next_action': next_action,
            'uncertainty': uncertainty_map,
            'heatmaps': heatmaps  # 组织成 heatmaps 字典，便于自动保存
        }
        
        # 返回结果
        return result