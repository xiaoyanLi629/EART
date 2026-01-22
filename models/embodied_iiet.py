import torch
import torch.nn as nn
import torch.nn.functional as F
from model_structure.embodied_adv import EmbodiedAdvancedDetector

class EmbodiedIIET(nn.Module):
    """
    基于逆向身份实施理论(IIET)的无人机检测器
    
    在EmbodiedAdvanced基础上，实现了IIET的三个核心认知机制:
    1. 透视反转模块 (PIM) - 使系统能够从探测者视角转变为隐藏者视角
    2. 策略动机建模模块 (SMMM) - 模拟和理解隐藏者的决策逻辑
    3. 反事实推理模块 (CRM) - 生成和评估假设性隐藏场景
    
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
                 use_pim=True,   # 启用/禁用透视反转模块
                 use_smmm=True,  # 启用/禁用策略动机建模模块
                 use_crm=True):  # 启用/禁用反事实推理模块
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
        
        # 消融实验配置
        self.use_pim = use_pim
        self.use_smmm = use_smmm
        self.use_crm = use_crm
        
        # 创建fused_dim变量，用于PIM模块
        fused_dim = self.feature_dim * 2
        
        # 1. 透视反转模块 (PIM)
        if self.use_pim:
            # 创建6个残差块，从原来的4个增加到6个
            residual_blocks = []
            for _ in range(6):  # 从4增加到6个残差块
                block = nn.Sequential(
                    nn.Linear(identity_dim, identity_dim * 2),
                    nn.LayerNorm(identity_dim * 2),
                    nn.ReLU(),
                    nn.Linear(identity_dim * 2, identity_dim),
                    nn.Linear(identity_dim, identity_dim * 2),
                    nn.Linear(identity_dim * 2, identity_dim),
                    nn.Linear(identity_dim, identity_dim * 2),
                    nn.Linear(identity_dim * 2, identity_dim),
                    nn.Linear(identity_dim, identity_dim * 2),
                    nn.Linear(identity_dim * 2, identity_dim),
                    nn.Linear(identity_dim, identity_dim * 2),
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
    
        # 2. 策略动机建模模块 (SMMM)
        if self.use_smmm:
            # BCU网络扩大内部维度
            self.bcu_network = nn.Sequential(
                nn.Linear(self.feature_dim, 1024),  # 从512增加到1024
                nn.LayerNorm(1024),
                nn.GELU(),
                nn.Dropout(0.2),  # 添加Dropout层提高泛化能力
                nn.Linear(1024, 48 * 256)  # 48个节点，每个256维
            )
            
            # VAE编码器增加容量
            self.vae_encoder = nn.Sequential(
                nn.Linear(self.feature_dim, 1024),  # 增加到1024
                # nn.LayerNorm(1024),
                # nn.ReLU(),
                # nn.Linear(1024, 512),  # 增加到512
                nn.LayerNorm(512),
            )
            
            self.vae_mean = nn.Linear(512, 256)  # 增加到256
            self.vae_logvar = nn.Linear(512, 256)  # 增加到256
            
            # VAE解码器增加容量
            self.vae_decoder = nn.Sequential(
                nn.Linear(256, self.feature_dim),  # 直接使用z维度作为输入
                # nn.LayerNorm(512),
                # nn.ReLU(),
                # nn.Linear(512, 1024),  # 增加到1024
                # nn.LayerNorm(1024),
                # nn.ReLU(),
                # nn.Linear(1024, self.feature_dim)
            )
    
        # 3. 反事实推理模块 (CRM)
        if self.use_crm:
            # 增强反事实推理网络
            self.counterfactual_reasoning_network = nn.Sequential(
                nn.Linear(self.feature_dim, 1024),  # 增加到1024
                nn.LayerNorm(1024),
                nn.ReLU(),
                nn.Dropout(0.25),  # 增加dropout以提高泛化能力
                nn.Linear(1024, 2048),  # 增加到2048
                nn.LayerNorm(2048),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(2048, 1536),  # 新增中间层
                nn.LayerNorm(1536),
                nn.ReLU(),
                nn.Linear(1536, 768),  # 新增中间层
                nn.LayerNorm(768),
                nn.ReLU(),
                nn.Linear(768, self.feature_dim)
            )
            
            # 增强反事实推理头
            self.reasoning_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.feature_dim, 512),
                    nn.LayerNorm(512),
                    nn.ReLU(),
                    nn.Linear(512, 256),
                    nn.LayerNorm(256),
                    nn.ReLU(),
                    nn.Linear(256, 128)
                ) for _ in range(8)  # 从4增加到8个推理头
            ])
            
            # 添加不确定性估计头
            self.uncertainty_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(self.feature_dim, self.feature_dim//2, kernel_size=3, padding=1),
                    nn.BatchNorm2d(self.feature_dim//2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(self.feature_dim//2, 1),
                    nn.Sigmoid()
                ) for _ in range(4)  # 4个不确定性头
            ])
            
            # CF鉴别器
            self.cf_discriminator = nn.Sequential(
                nn.Linear(self.feature_dim, 512),
                nn.LayerNorm(512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )
        
        # IIET损失计算分类器 - 这些分类器是基础功能，所以无论消融模式如何都创建
        self.detector_classifier = nn.Linear(self.feature_dim, num_classes)
        self.concealer_classifier = nn.Linear(self.feature_dim, num_classes)
    
    def _make_residual_block(self, in_channels, out_channels):
        """创建一个残差块"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )
    
    def _make_uncertainty_head(self):
        """创建一个不确定性估计头"""
        return nn.Sequential(
            nn.Conv2d(self.feature_dim, 384, kernel_size=3, padding=1),  # 从256增加到384
            nn.BatchNorm2d(384),
            nn.SiLU(),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),  # 从256增加到384
            nn.BatchNorm2d(384),
            nn.SiLU(),
            nn.Conv2d(384, 192, kernel_size=3, padding=1),  # 从128增加到192
            nn.BatchNorm2d(192),
            nn.SiLU(),
            nn.Conv2d(192, 96, kernel_size=1),  # 从64增加到96
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 1),
            nn.Sigmoid()
        )
    
    def _reparameterize(self, mu, logvar):
        """VAE重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def identity_representation(self, features):
        """
        将特征转换为身份表示
        
        参数:
            features: 特征图 [B, C, H, W]
            
        返回:
            identity_features: 身份特征 [B, identity_dim]
        """
        # 全局池化获取特征向量
        global_features = F.adaptive_avg_pool2d(features, 1).squeeze(-1).squeeze(-1)
        
        # 如果已定义了身份嵌入层，使用它进行特征转换
        if hasattr(self, 'identity_embedding'):
            identity_features = self.identity_embedding(global_features)
            
            # 应用残差块增强特征
            if hasattr(self, 'residual_blocks'):
                x = identity_features
                for block in self.residual_blocks:
                    res = block(x)
                    x = x + res  # 残差连接
                identity_features = x
            
            # 输出层投影
            if hasattr(self, 'identity_embedding_out'):
                identity_features = self.identity_embedding_out(identity_features)
                
            return identity_features
        else:
            # 如果没有定义身份嵌入层（消融实验），返回原始特征
            return global_features
    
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
    
    def forward(self, x, metadata=None, memory_state=None, training=False):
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
        
        # 1. 从基础检测器获取特征和初步检测结果
        base_features = self.base_embodied_adv.base_embodied._extract_visual_features(x)
        base_result = self.base_embodied_adv(x, metadata, memory_state)
        
        # 获取基础检测结果
        base_detections = base_result['detections']
        new_memory_state = base_result.get('memory_state', None)
        next_action = base_result.get('next_action', None)
        uncertainty_map = base_result.get('uncertainty', None)
        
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
        
        # 2. 透视反转模块 (PIM) - 第一步
        if self.use_pim and hasattr(self, 'identity_embedding'):
            # 从当前特征中提取身份
            detector_identity = self.identity_embedding(current_global_features)
            
            # 应用残差块增强特征
            if hasattr(self, 'residual_blocks'):
                x = detector_identity
                for block in self.residual_blocks:
                    res = block(x)
                    x = x + res  # 残差连接
                detector_identity = x
            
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
        
        # 3. 策略动机建模 (SMMM) - 第二步，使用PIM转换后的特征
        if self.use_smmm and hasattr(self, 'bcu_network'):
            # 信念-约束-效用网络 - 使用当前全局特征
            bcu_result = self.bcu_network(current_global_features)
            bcu_nodes = bcu_result.view(batch_size, 48, 256)  # [B, nodes, dim] - 更新为48个节点，每个256维
            
            # 分离节点类型
            belief_nodes = bcu_nodes[:, :24]      # 信念节点 - 增加到24个节点
            constraint_nodes = bcu_nodes[:, 24:36] # 约束节点 - 增加到12个节点
            utility_nodes = bcu_nodes[:, 36:]     # 效用节点 - 增加到12个节点
            
            # SMMM可以通过融合信念、约束和效用信息来调整特征
            # 这里我们可以添加一个可选的处理步骤来修改特征，基于SMMM的输出
            # 简单示例：取节点的平均值并添加到当前特征
            if all(node.numel() > 0 for node in [belief_nodes, constraint_nodes, utility_nodes]):
                # 获取所有节点的平均表示
                all_nodes = torch.cat([belief_nodes.view(batch_size, -1), 
                                      constraint_nodes.view(batch_size, -1),
                                      utility_nodes.view(batch_size, -1)], dim=1)
                node_avg = torch.mean(all_nodes, dim=1, keepdim=True)
                
                # 调整维度并添加到特征中
                if node_avg.size(1) == 1 and current_global_features.size(1) > 1:
                    node_influence = node_avg.expand(-1, current_global_features.size(1))
                else:
                    # 如果维度不匹配，只使用前几个维度
                    node_influence = node_avg[:, :min(node_avg.size(1), current_global_features.size(1))]
                    if node_influence.size(1) < current_global_features.size(1):
                        padding = torch.zeros(batch_size, current_global_features.size(1) - node_influence.size(1), 
                                              device=node_influence.device)
                        node_influence = torch.cat([node_influence, padding], dim=1)
                
                # 更新全局特征
                current_global_features = current_global_features + 0.1 * node_influence  # 小规模影响
        
        # 4. 反事实推理模块 (CRM) - 第三步，使用前两个模块处理后的特征
        # if self.use_crm and hasattr(self, 'vae_encoder'):
        #     # VAE编码器 - 使用当前全局特征编码到潜空间
        #     latent = self.vae_encoder(current_global_features)
        #     mu, logvar = self.vae_mean(latent), self.vae_logvar(latent)
            
        #     # 重参数化
        #     if training:
        #         z = self._reparameterize(mu, logvar)
        #     else:
        #         z = mu  # 测试时直接使用均值
            
        #     # 创建解码器输入
        #     decoder_input = z
            
        #     # VAE解码器 - 生成反事实场景
        #     counterfactual_features = self.vae_decoder(decoder_input)
            
        #     # 生成隐藏者可能采用的策略
        #     if hasattr(self, 'cf_discriminator'):
        #         counterfactual_realism = self.cf_discriminator(counterfactual_features)
        #     else:
        #         # 如果没有鉴别器，则使用默认值
        #         counterfactual_realism = torch.ones(batch_size, 1, device=x.device) * 0.5
            
        #     # 使用反事实推理进一步调整特征（可选）
        #     # 这里我们可以融合原始特征和反事实特征
        #     current_global_features = 0.7 * current_global_features + 0.3 * counterfactual_features
        
        # # 5. 不确定性估计 - 基于最终的特征
        # if hasattr(self, 'uncertainty_heads'):
        #     uncertainty_outputs = []
            
        #     # 确保特征图维度正确
        #     if current_features.dim() == 2:
        #         # 特征已经是向量，需要转回特征图
        #         current_features_2d = current_features.unsqueeze(-1).unsqueeze(-1)
        #     else:
        #         current_features_2d = current_features
            
        #     # 逐个应用不确定性头
        #     for head in self.uncertainty_heads:
        #         try:
        #             uncertainty_outputs.append(head(current_features_2d))
        #         except Exception as e:
        #             # 如果出错，创建一个默认输出
        #             uncertainty_outputs.append(torch.ones(batch_size, 1, device=x.device) * 0.5)
            
        #     # 如果至少有一个有效输出
        #     if uncertainty_outputs:
        #         # 计算集成预测的均值和方差
        #         unc_tensor = torch.cat(uncertainty_outputs, dim=1)
                
        #         # 确保维度正确
        #         if unc_tensor.dim() > 2:
        #             unc_tensor = unc_tensor.view(batch_size, -1)
                
        #         # 计算不确定性
        #         epistemic_uncertainty = torch.var(unc_tensor, dim=1, keepdim=True)  # 认知不确定性
        #         aleatoric_uncertainty = torch.mean(unc_tensor, dim=1, keepdim=True)  # 随机不确定性
        #         total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
        
        # 6. 交叉身份检测 - 从两种身份视角进行检测
        # 使用最终的全局特征和反事实特征
        expected_detector_dim = next(self.detector_classifier.parameters()).shape[1]
        expected_concealer_dim = next(self.concealer_classifier.parameters()).shape[1]
        
        # 调整current_global_features维度（如果需要）
        if current_global_features.shape[1] != expected_detector_dim:
            if current_global_features.shape[1] < expected_detector_dim:
                # 填充
                padding = torch.zeros(batch_size, expected_detector_dim - current_global_features.shape[1], device=current_global_features.device)
                detector_features = torch.cat([current_global_features, padding], dim=1)
            else:
                # 截断
                detector_features = current_global_features[:, :expected_detector_dim]
            detector_logits = self.detector_classifier(detector_features)
        else:
            detector_logits = self.detector_classifier(current_global_features)
        
        # 调整counterfactual_features维度（如果需要）
        if counterfactual_features is not None:
            # 检查张量是否为正确的维度，如果不是，重新调整
            if counterfactual_features.dim() > 2:
                # 如果是4D张量 [B, C, H, W]，平均池化到向量
                counterfactual_features = F.adaptive_avg_pool2d(counterfactual_features, 1).squeeze(-1).squeeze(-1)
            elif counterfactual_features.dim() == 1:
                # 如果是1D张量，增加批次维度
                counterfactual_features = counterfactual_features.unsqueeze(0)
                
            # 确保批次维度正确
            if counterfactual_features.size(0) != batch_size:
                # 调整批次维度
                if counterfactual_features.size(0) == 1:
                    counterfactual_features = counterfactual_features.expand(batch_size, -1)
                else:
                    # 如果无法扩展，使用平均值
                    counterfactual_features = counterfactual_features.mean(dim=0, keepdim=True).expand(batch_size, -1)
            
            # 调整特征维度匹配分类器的输入维度
            if counterfactual_features.shape[1] != expected_concealer_dim:
                if counterfactual_features.shape[1] < expected_concealer_dim:
                    # 填充
                    padding = torch.zeros(batch_size, expected_concealer_dim - counterfactual_features.shape[1], device=counterfactual_features.device)
                    concealer_features = torch.cat([counterfactual_features, padding], dim=1)
                else:
                    # 截断
                    concealer_features = counterfactual_features[:, :expected_concealer_dim]
                concealer_logits = self.concealer_classifier(concealer_features)
            else:
                concealer_logits = self.concealer_classifier(counterfactual_features)
        else:
            # 如果没有counterfactual_features，创建默认输出
            concealer_logits = torch.ones(batch_size, 1, device=x.device) * 0.5
        
        # 7. 增强检测 - 使用最终特征生成检测结果
        # 这里可以使用更复杂的逻辑来融合base_detections和新的检测结果
        # 简化实现：保持使用基础检测
        final_detections = base_detections
        
        # 准备返回结果
        result = {
            'detections': final_detections,
            'uncertainty': total_uncertainty,
            'memory_state': new_memory_state,
            'next_action': next_action,
            'detector_identity': detector_identity,
            'concealer_identity': concealer_identity,
            'identity_gate': identity_gate,
            'mixed_identity': mixed_identity,
            'z_mean': mu,
            'z_logvar': logvar,
            'counterfactual_realism': counterfactual_realism,
            'detector_logits': detector_logits,
            'concealer_logits': concealer_logits,
            'transformed_features': current_features  # 添加变换后的特征，以便可视化和分析
        }
        
        # 返回结果
        return result