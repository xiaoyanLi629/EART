from utils import (
    seed_everything, save_checkpoint, load_checkpoint, 
    evaluate_model, visualize_predictions, setup_logger,
    DetectionLoss
)

# 打印模型结构的函数
def print_model_summary(model, model_type='basic'):
    """打印模型结构和参数信息"""
    print("\n" + "="*50)
    print("无人机罂粟检测模型结构:")
    print("="*50)
    
    # 计算各层参数
    total_params = 0
    trainable_params = 0
    
    # 实际使用的模块参数
    active_params = 0
    inactive_params = 0
    
    # 标记不应计算的参数
    skip_prefixes = []
    
    # 根据模型类型和使用的模块判断哪些参数前缀应该被跳过
    if model_type == 'embodied_iiet':
        if not model.use_pim:
            skip_prefixes.extend(['identity_representation', 'identity_embedding', 'perspective_transform', 'uncertainty_gate'])
        if not model.use_smmm:
            skip_prefixes.append('bcu_network')
        if not model.use_crm:
            skip_prefixes.extend(['vae_encoder', 'vae_decoder', 'uncertainty_heads', 'cf_discriminator'])
    elif model_type == 'embodied_eart' and hasattr(model, 'use_mcg'): 
        # EmbodiedEART和EmbodiedEART_2都可能有这个属性
        if not model.use_pim:
            skip_prefixes.extend(['identity_coherence', 'coherence_gate'])
        if not model.use_mcg:
            skip_prefixes.extend(['metacognitive_layer', 'identity_conflict_detector', 'task_preservation'])
        if not model.use_esa:
            skip_prefixes.extend(['environment_feature_extractor', 'terrain_analyzer', 
                                'concealment_analyzer', 'accessibility_analyzer', 
                                'suitability_fusion', 'region_proposal'])
        # 检查base_iiet中的模块
        if hasattr(model, 'base_iiet'):
            if not model.base_iiet.use_pim:
                skip_prefixes.extend(['base_iiet.identity_representation', 'base_iiet.identity_embedding', 
                                    'base_iiet.perspective_transform', 'base_iiet.uncertainty_gate'])
            if not model.base_iiet.use_smmm:
                skip_prefixes.append('base_iiet.bcu_network')
            if not model.base_iiet.use_crm:
                skip_prefixes.extend(['base_iiet.vae_encoder', 'base_iiet.vae_decoder', 
                                    'base_iiet.uncertainty_heads', 'base_iiet.cf_discriminator'])
    
    for name, parameter in model.named_parameters():
        param_count = parameter.numel()
        total_params += param_count
        if parameter.requires_grad:
            trainable_params += param_count
        
        # 判断该参数是否属于禁用的模块
        is_inactive = any(prefix in name for prefix in skip_prefixes)
        if is_inactive:
            inactive_params += param_count
        else:
            active_params += param_count
            
        # 输出参数信息时标记不活跃的模块
        inactive_marker = " (未使用)" if is_inactive else ""
        # print(f"{name}: {parameter.shape} = {param_count:,} 参数{'' if parameter.requires_grad else ' (冻结)'}{inactive_marker}")
    
    print("-"*50)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"实际使用的参数: {active_params:,}")
    print(f"未使用的参数: {inactive_params:,}")
    print(f"实际模型大小: {active_params/1e6:.2f}M 参数")
    print("="*50 + "\n")
    
    # 根据模型类型打印相应信息
    if model_type == 'basic':
        print(f"模型类型: DroneVisionPoppyDetector (基础模型)")
        if hasattr(model, 'backbone'):
            print(f"主干网络: {model.backbone.__class__.__name__}")
        if hasattr(model, 'detection_head'):
            print(f"检测头: {model.detection_head.__class__.__name__}")
        if hasattr(model, 'feature_enhancement'):
            print(f"特征增强: {model.feature_enhancement.__class__.__name__}")
    elif model_type == 'embodied':
        print(f"模型类型: EmbodiedDroneDetector (具身智能增强模型)")
        if hasattr(model, 'base_detector'):
            print(f"基础检测器: {model.base_detector.__class__.__name__}")
        if hasattr(model, 'multimodal_perception'):
            print(f"多模态感知: {model.multimodal_perception.__class__.__name__}")
        if hasattr(model, 'use_memory') and model.use_memory and hasattr(model, 'memory_module'):
            print(f"时空记忆: {model.memory_module.__class__.__name__}")
        if hasattr(model, 'use_active_perception') and model.use_active_perception and hasattr(model, 'active_perception'):
            print(f"主动感知: {model.active_perception.__class__.__name__}")
        if hasattr(model, 'environment_adapter'):
            print(f"环境适应: {model.environment_adapter.__class__.__name__}")
    elif model_type == 'embodied_adv':
        print(f"模型类型: EmbodiedAdvancedDetector (高级具身智能增强模型)")
        if hasattr(model, 'base_embodied'):
            print(f"基础具身智能: {model.base_embodied.__class__.__name__}")
        if hasattr(model, 'enhanced_fusion'):
            print(f"增强融合: {model.enhanced_fusion.__class__.__name__}")
        if hasattr(model, 'hard_example_enhancer'):
            print(f"硬样本增强: {model.hard_example_enhancer.__class__.__name__}")
        if hasattr(model, 'use_active_perception') and model.use_active_perception and hasattr(model, 'uncertainty_calibration'):
            print(f"不确定性校准: {model.uncertainty_calibration.__class__.__name__}")
    elif model_type == 'embodied_iiet':
        # 为IIET模型添加特殊处理
        print(f"模型类型: EmbodiedIIET (逆向身份实施理论模型)")
        print(f"基础检测器: {model.base_embodied_adv.__class__.__name__}")
        
        # 显示启用/禁用的模块状态
        print("\n消融实验配置:")
        
        # 计算各模块参数数量
        pim_params = 0
        smmm_params = 0
        crm_params = 0
        base_params = 0
        
        # 检查PIM模块状态和参数
        if model.use_pim and hasattr(model, 'identity_representation'):
            pim_modules = ['identity_representation', 'identity_embedding', 'perspective_transform', 'uncertainty_gate']
            for name, param in model.named_parameters():
                for module in pim_modules:
                    if module in name:
                        pim_params += param.numel()
                        break
            print(f"- 透视反转模块 (PIM): 启用 ({pim_params:,} 参数)")
        else:
            print("- 透视反转模块 (PIM): 禁用")
        
        # 检查SMMM模块状态和参数
        if model.use_smmm and hasattr(model, 'bcu_network'):
            for name, param in model.named_parameters():
                if 'bcu_network' in name:
                    smmm_params += param.numel()
            print(f"- 策略动机建模模块 (SMMM): 启用 ({smmm_params:,} 参数)")
        else:
            print("- 策略动机建模模块 (SMMM): 禁用")
        
        # 检查CRM模块状态和参数
        if model.use_crm and hasattr(model, 'vae_encoder'):
            crm_modules = ['vae_encoder', 'vae_decoder', 'uncertainty_heads', 'cf_discriminator']
            for name, param in model.named_parameters():
                for module in crm_modules:
                    if module in name:
                        crm_params += param.numel()
                        break
            print(f"- 反事实推理模块 (CRM): 启用 ({crm_params:,} 参数)")
        else:
            print("- 反事实推理模块 (CRM): 禁用")
        
        # 计算基础部分参数 (现在使用active_params而不是total_params)
        base_params = active_params - pim_params - smmm_params - crm_params
        
        # 显示参数百分比
        if active_params > 0:
            print(f"\n参数分布:")
            print(f"- 基础模型部分: {base_params:,} ({base_params/active_params*100:.1f}%)")
            if model.use_pim and hasattr(model, 'identity_representation'):
                print(f"- PIM模块: {pim_params:,} ({pim_params/active_params*100:.1f}%)")
            if model.use_smmm and hasattr(model, 'bcu_network'):
                print(f"- SMMM模块: {smmm_params:,} ({smmm_params/active_params*100:.1f}%)")
            if model.use_crm and hasattr(model, 'vae_encoder'):
                print(f"- CRM模块: {crm_params:,} ({crm_params/active_params*100:.1f}%)")
    elif model_type == 'embodied_eart':
        # 为EART模型添加特殊处理
        print(f"模型类型: EmbodiedEART (增强认知适应与检索转换模型)")
        if hasattr(model, 'base_iiet'):
            print(f"基础检测器: {model.base_iiet.__class__.__name__}")
        
        # 显示启用/禁用的模块状态
        print("\n模块配置:")
        
        # 计算各模块参数数量
        pim_params = 0
        mcg_params = 0
        esa_params = 0
        base_iiet_params = 0
        smmm_params = 0
        crm_params = 0
        
        # 检查基础IIET模块中的PIM状态和参数
        if hasattr(model, 'base_iiet') and hasattr(model.base_iiet, 'use_pim'):
            base_use_pim = model.base_iiet.use_pim
            if base_use_pim:
                for name, param in model.base_iiet.named_parameters():
                    if any(module in name for module in ['identity_representation', 'identity_embedding', 'perspective_transform', 'uncertainty_gate']):
                        pim_params += param.numel()
                print(f"- IIET-透视反转模块 (PIM): 启用 ({pim_params:,} 参数)")
            else:
                print("- IIET-透视反转模块 (PIM): 禁用")
        
        # 检查基础IIET模块中的SMMM状态和参数
        if hasattr(model, 'base_iiet') and hasattr(model.base_iiet, 'use_smmm'):
            base_use_smmm = model.base_iiet.use_smmm
            if base_use_smmm:
                for name, param in model.base_iiet.named_parameters():
                    if 'bcu_network' in name:
                        smmm_params += param.numel()
                print(f"- IIET-策略动机建模模块 (SMMM): 启用 ({smmm_params:,} 参数)")
            else:
                print("- IIET-策略动机建模模块 (SMMM): 禁用")
        
        # 检查基础IIET模块中的CRM状态和参数
        if hasattr(model, 'base_iiet') and hasattr(model.base_iiet, 'use_crm'):
            base_use_crm = model.base_iiet.use_crm
            if base_use_crm:
                for name, param in model.base_iiet.named_parameters():
                    if any(module in name for module in ['vae_encoder', 'vae_decoder', 'uncertainty_heads', 'cf_discriminator']):
                        crm_params += param.numel()
                print(f"- IIET-反事实推理模块 (CRM): 启用 ({crm_params:,} 参数)")
            else:
                print("- IIET-反事实推理模块 (CRM): 禁用")
        
        # 检查EART特有的PIM扩展状态和参数 - 修复检查模型状态
        pim_ext_params = 0
        if hasattr(model, 'use_pim') and model.use_pim and hasattr(model, 'identity_coherence'):
            pim_ext_modules = ['identity_coherence', 'coherence_gate']
            for name, param in model.named_parameters():
                for module in pim_ext_modules:
                    if module in name and 'base_iiet' not in name:  # 排除基础IIET中的参数
                        pim_ext_params += param.numel()
                        break
            print(f"- 连贯身份一致性 (PIM扩展): 启用 ({pim_ext_params:,} 参数)")
        else:
            print("- 连贯身份一致性 (PIM扩展): 禁用")
        
        # 检查MCG模块状态和参数 - 修复检查模型状态
        if hasattr(model, 'use_mcg') and model.use_mcg and hasattr(model, 'metacognitive_layer'):
            mcg_modules = ['metacognitive_layer', 'identity_conflict_detector', 'task_preservation']
            for name, param in model.named_parameters():
                for module in mcg_modules:
                    if module in name and 'base_iiet' not in name:  # 排除基础IIET中的参数
                        mcg_params += param.numel()
                        break
            print(f"- 元认知区分模块 (MCG): 启用 ({mcg_params:,} 参数)")
        else:
            print("- 元认知区分模块 (MCG): 禁用")
        
        # 检查ESA模块状态和参数 - 修复检查模型状态
        if hasattr(model, 'use_esa') and model.use_esa and hasattr(model, 'environment_feature_extractor'):
            esa_modules = ['environment_feature_extractor', 'terrain_analyzer', 
                          'concealment_analyzer', 'accessibility_analyzer', 
                          'suitability_fusion', 'region_proposal']
            for name, param in model.named_parameters():
                for module in esa_modules:
                    if module in name and 'base_iiet' not in name:  # 排除基础IIET中的参数
                        esa_params += param.numel()
                        break
            print(f"- 环境适应性评估模块 (ESA): 启用 ({esa_params:,} 参数)")
        else:
            print("- 环境适应性评估模块 (ESA): 禁用")
        
        # 计算基础IIET模块参数(除去PIM/SMMM/CRM已计算的部分)
        if hasattr(model, 'base_iiet'):
            for name, param in model.base_iiet.named_parameters():
                is_counted = False
                # 检查是否已经计入PIM/SMMM/CRM
                if hasattr(model.base_iiet, 'use_pim') and model.base_iiet.use_pim and any(module in name for module in ['identity_representation', 'identity_embedding', 'perspective_transform', 'uncertainty_gate']):
                    is_counted = True
                if hasattr(model.base_iiet, 'use_smmm') and model.base_iiet.use_smmm and 'bcu_network' in name:
                    is_counted = True
                if hasattr(model.base_iiet, 'use_crm') and model.base_iiet.use_crm and any(module in name for module in ['vae_encoder', 'vae_decoder', 'uncertainty_heads', 'cf_discriminator']):
                    is_counted = True
                if not is_counted:
                    base_iiet_params += param.numel()
            
        # 计算其他参数(EART特有的,除去MCG/ESA/PIM扩展已计算的部分)
        other_params = active_params - base_iiet_params - pim_params - smmm_params - crm_params - mcg_params - esa_params
        
        # 显示参数百分比
        if active_params > 0:
            print(f"\n参数分布:")
            print(f"- 基础IIET模型: {base_iiet_params:,} ({base_iiet_params/active_params*100:.1f}%)")
            if pim_params > 0:
                print(f"- IIET-PIM模块: {pim_params:,} ({pim_params/active_params*100:.1f}%)")
            if smmm_params > 0:
                print(f"- IIET-SMMM模块: {smmm_params:,} ({smmm_params/active_params*100:.1f}%)")
            if crm_params > 0:
                print(f"- IIET-CRM模块: {crm_params:,} ({crm_params/active_params*100:.1f}%)")
            if hasattr(model, 'use_pim') and model.use_pim and pim_ext_params > 0:
                print(f"- 连贯身份模块(PIM扩展): {pim_ext_params:,} ({pim_ext_params/active_params*100:.1f}%)")
            if hasattr(model, 'use_mcg') and model.use_mcg and mcg_params > 0:
                print(f"- 元认知模块(MCG): {mcg_params:,} ({mcg_params/active_params*100:.1f}%)")
            if hasattr(model, 'use_esa') and model.use_esa and esa_params > 0:
                print(f"- 环境适应模块(ESA): {esa_params:,} ({esa_params/active_params*100:.1f}%)")
            print(f"- 其他参数: {other_params:,} ({other_params/active_params*100:.1f}%)")
            
            # 打印一致性因子
            if hasattr(model, 'coherence_factor'):
                print(f"\n身份一致性因子: {model.coherence_factor:.2f}")
    elif model_type == 'yolov11':
        print(f"模型类型: YOLOv11DroneDetector (YOLO模型)")
        if hasattr(model, 'backbone'):
            print(f"主干网络: {model.backbone.__class__.__name__}")
        if hasattr(model, 'neck'):
            print(f"特征融合: {model.neck.__class__.__name__}")
        if hasattr(model, 'head'):
            print(f"检测头: {model.head.__class__.__name__}")
    elif model_type == 'fasterrcnn':
        print(f"模型类型: FasterRCNNDroneDetector (Faster R-CNN模型)")
        if hasattr(model, 'backbone'):
            print(f"主干网络: {model.backbone.__class__.__name__}")
        if hasattr(model, 'rpn'):
            print(f"区域建议网络: {model.rpn.__class__.__name__}")
        if hasattr(model, 'roi_heads'):
            print(f"ROI头: {model.roi_heads.__class__.__name__}")
    elif model_type == 'rtdetr':
        print(f"模型类型: RTDETRDroneDetector (实时DETR模型)")
        if hasattr(model, 'backbone'):
            print(f"主干网络: {model.backbone.__class__.__name__}")
        if hasattr(model, 'transformer_encoder'):
            print(f"Transformer编码器: {model.transformer_encoder.__class__.__name__}")
        if hasattr(model, 'transformer_decoder'):
            print(f"Transformer解码器: {model.transformer_decoder.__class__.__name__}")
    elif model_type == 'nanodet':
        print(f"模型类型: NanoDetDroneDetector (超轻量级检测模型)")
        if hasattr(model, 'backbone'):
            print(f"主干网络: {model.backbone.__class__.__name__}")
        if hasattr(model, 'gfl_cls'):
            print(f"分类头: GFL分类器")
        if hasattr(model, 'gfl_reg'):
            print(f"回归头: GFL回归器")
    else:
        print(f"模型类型: {model_type}")
    
    print("\n" + "="*50 + "\n")