import argparse

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='无人机罂粟检测训练')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='数据目录，可使用data或uav_dataset')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='basic',
                        choices=['basic', 'embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart', 'yolov11', 'yolov7', 'fasterrcnn', 'rtdetr', 'nanodet'],
                        help='模型类型: basic(基础), yolov7, yolov11, fasterrcnn, rtdetr, nanodet, embodied(具身智能), embodied_adv(高级具身智能), embodied_iiet(IIET实现), embodied_eart(EART实现)')
    parser.add_argument('--model_size', type=str, default='tiny',
                        choices=['tiny', 'small', 'base', 'large'],
                        help='模型大小: tiny, small, base, large')
    parser.add_argument('--img_size', type=int, default=224,
                        help='输入图像大小')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='训练批次大小')
    parser.add_argument('--max_boxes', type=int, default=20,
                        help='每张图像最大检测框数量')
    parser.add_argument('--iou_threshold', type=float, default=0.3,
                        help='IoU阈值')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                        help='置信度阈值')
    # 添加预训练权重参数
    parser.add_argument('--use_pretrained', action='store_true',
                       help='是否使用预训练权重')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=2000,
                        help='训练轮次')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='数据加载器工作进程数')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='恢复训练的检查点路径')
    parser.add_argument('--new_optimizer', action='store_true',
                        help='创建新的优化器而不是从检查点加载优化器状态')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='输出目录')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--eval_interval', type=int, default=500,
                        help='评估间隔(轮次)')
    parser.add_argument('--save_interval', type=int, default=1000,
                        help='保存间隔(轮次)')
    parser.add_argument('--vis_interval', type=int, default=1000,
                        help='可视化保存间隔(轮次)，控制train/val/test全数据集可视化的频率')
    parser.add_argument('--generate_heatmap', action='store_true',
                        help='在测试阶段生成热力图（仅适用于支持的模型类型）')
    
    # 具身智能模型参数
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='是否冻结骨干网络')
    parser.add_argument('--use_memory', action='store_true',
                        help='是否使用时空记忆模块')
    parser.add_argument('--use_active_perception', action='store_true',
                        help='是否使用主动感知模块')
    parser.add_argument('--memory_size', type=int, default=64,
                        help='记忆模块大小')
    
    # 高级具身智能模型特有参数
    parser.add_argument('--uncertainty_threshold', type=float, default=0.3,
                        help='不确定性阈值，用于高级具身智能模型')
    
    # IIET模型特有参数
    parser.add_argument('--use_pim', action='store_true',
                        help='是否使用透视反转模块(IIET模型特有)')
    parser.add_argument('--use_smmm', action='store_true',
                        help='是否使用策略动机建模模块(IIET模型特有)')
    parser.add_argument('--use_crm', action='store_true',
                        help='是否使用反事实推理模块(IIET模型特有)')
    # IIET和EART模型消融实验参数
    parser.add_argument('--ablation_mode', type=str, default=None, 
                        choices=[None, 'no_pim', 'no_smmm', 'no_crm', 'baseline', 'full',  # IIET模型消融选项
                                'no_mcg', 'no_esa', 'only_mcg', 'only_esa'],  # EART模型消融选项
                        help='模型消融实验模式，用于IIET和EART模型。IIET模型支持：no_pim(禁用透视反转)、'
                             'no_smmm(禁用策略动机建模)、no_crm(禁用反事实推理)、baseline(禁用所有模块)、'
                             'full(启用所有模块)；EART模型支持：no_mcg(禁用元认知)、no_esa(禁用环境适应性评估)等')
    
    # EART模型特有参数
    parser.add_argument('--coherence_factor', type=float, default=0.8,
                        help='身份一致性因子，用于控制时间一致性身份表示中新旧身份的融合比例，值越大保留旧身份比例越高(EART模型特有)')
    parser.add_argument('--use_mcg', action='store_true',
                        help='是否启用元认知模块(MCG)，该模块可监控和维护模型在角色转换过程中的认知状态(EART模型特有)')
    parser.add_argument('--use_esa', action='store_true',
                        help='是否启用环境适应性评估模块(ESA)，该模块可分析环境条件并调整检测策略(EART模型特有)')
    parser.add_argument('--use_ossicilation', action='store_true',
                        help='是否启用震荡模块(EART模型特有)')
    
    return parser.parse_args()