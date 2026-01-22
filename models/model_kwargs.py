def create_model_config_embodied(kwargs):

    # 提取具身智能模型参数
    use_memory = kwargs.get('use_memory', True)
    use_active_perception = kwargs.get('use_active_perception', True)
    memory_size = kwargs.get('memory_size', 64)
    
    return use_memory, use_active_perception, memory_size   

def create_model_config_embodied_adv(kwargs):
    # 提取高级具身智能模型参数
    use_memory = kwargs.get('use_memory', True)
    use_active_perception = kwargs.get('use_active_perception', True)
    memory_size = kwargs.get('memory_size', 64)
    uncertainty_threshold = kwargs.get('uncertainty_threshold', 0.3)

    return use_memory, use_active_perception, memory_size, uncertainty_threshold

def create_model_config_iiet(kwargs):

    # 提取IIET模型参数
    use_memory = kwargs.get('use_memory', True)
    use_active_perception = kwargs.get('use_active_perception', True)
    memory_size = kwargs.get('memory_size', 64)
    uncertainty_threshold = kwargs.get('uncertainty_threshold', 0.3)
    use_pim = kwargs.get('use_pim', True)
    use_smmm = kwargs.get('use_smmm', True)
    use_crm = kwargs.get('use_crm', True)
    
    # 处理消融实验模式
    ablation_mode = kwargs.get('ablation_mode', None)
    if ablation_mode:
        if ablation_mode == 'no_pim':
            use_pim = False
            use_smmm = True
            use_crm = True
        if ablation_mode == 'no_smmm':
            use_pim = True
            use_smmm = False
            use_crm = True
        if ablation_mode == 'no_crm':
            use_pim = True
            use_smmm = True
            use_crm = False
        if ablation_mode == 'only_pim':
            use_pim = True
            use_smmm = False
            use_crm = False
        if ablation_mode == 'only_smmm':
            use_pim = False
            use_smmm = True
            use_crm = False
        if ablation_mode == 'only_crm':
            use_pim = False
            use_smmm = False
            use_crm = True
        if ablation_mode == 'baseline':
            use_pim = False
            use_smmm = False
            use_crm = False
        if ablation_mode == 'full':
            use_pim = True
            use_smmm = True
            use_crm = True

    return use_memory, use_active_perception, memory_size, uncertainty_threshold, use_pim, use_smmm, use_crm

def create_model_config_eart(kwargs):

    # 提取EART模型参数
    use_memory = kwargs.get('use_memory', True)
    use_active_perception = kwargs.get('use_active_perception', True)
    memory_size = kwargs.get('memory_size', 64)
    uncertainty_threshold = kwargs.get('uncertainty_threshold', 0.3)
    coherence_factor = kwargs.get('coherence_factor', 0.8)
    use_pim = kwargs.get('use_pim', True)
    use_smmm = kwargs.get('use_smmm', True)
    use_crm = kwargs.get('use_crm', True)
    use_mcg = kwargs.get('use_mcg', True)
    use_esa = kwargs.get('use_esa', True)
    
    # 处理消融实验模式
    ablation_mode = kwargs.get('ablation_mode', None)
    if ablation_mode:
        if ablation_mode == 'no_pim':
            use_pim = False
            use_smmm = True
            use_crm = True
            use_mcg = True
            use_esa = True
        if ablation_mode == 'no_smmm':
            use_pim = True
            use_smmm = False
            use_crm = True
            use_mcg = True
            use_esa = True
        if ablation_mode == 'no_crm':
            use_pim = True
            use_smmm = True
            use_crm = False
            use_mcg = True
            use_esa = True
        if ablation_mode == 'no_mcg':
            use_pim = True
            use_smmm = True
            use_crm = True
            use_mcg = False
            use_esa = True
        if ablation_mode == 'no_esa':
            use_pim = True
            use_smmm = True
            use_crm = True
            use_mcg = True
            use_esa = False
        if ablation_mode == 'only_pim':
            use_pim = True
            use_smmm = False
            use_crm = False
            use_mcg = False
            use_esa = False
        if ablation_mode == 'only_smmm':
            use_pim = False
            use_smmm = True
            use_crm = False
            use_mcg = False
            use_esa = False
        if ablation_mode == 'only_crm':
            use_pim = False
            use_smmm = False
            use_crm = True
            use_mcg = False
            use_esa = False
        if ablation_mode == 'only_mcg':
            use_pim = False
            use_smmm = False
            use_crm = False
            use_mcg = True
            use_esa = False
        if ablation_mode == 'only_esa':
            use_pim = False
            use_smmm = False
            use_crm = False
            use_mcg = False
            use_esa = True
        if ablation_mode == 'baseline':
            use_pim = False
            use_smmm = False
            use_crm = False
            use_mcg = False
            use_esa = False
        if ablation_mode == 'full':
            use_pim = True
            use_smmm = True
            use_crm = True
            use_mcg = True
            use_esa = True

    return use_memory, use_active_perception, memory_size, uncertainty_threshold, coherence_factor, use_pim, use_smmm, use_crm, use_mcg, use_esa