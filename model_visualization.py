import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import torchvision.models as models
import timm

import warnings
import math

# 抑制timm加载预训练模型时的 "Unexpected keys" 警告
warnings.filterwarnings("ignore", message="Unexpected key\(s\) in state_dict.*")
warnings.filterwarnings("ignore", message=".*Missing key\(s\) in state_dict.*")

from model_structure.basic import DroneVisionDetector
from model_structure.rtdetr import RTDETRDroneDetector
from model_structure.fasterrcnn import FasterRCNNDroneDetector
from model_structure.nanodet import NanoDetDroneDetector
from model_structure.yolov11 import YOLOv11DroneDetector
from model_structure.yolov7 import YOLOv7DroneDetector

from model_structure.embodied import EmbodiedDroneDetector
from model_structure.embodied_adv import EmbodiedAdvancedDetector
# from model_structure.embodied_iiet import EmbodiedIIET
from model_structure.embodied_iiet_new import EmbodiedIIET
# from model_structure.embodied_eart import EmbodiedEART
from model_structure.embodied_eart_new import EmbodiedEART

from model_structure.model_kwargs import create_model_config_embodied
from model_structure.model_kwargs import create_model_config_embodied_adv
from model_structure.model_kwargs import create_model_config_iiet
# from model_structure.model_kwargs import create_model_config_eart
from model_structure.model_kwargs import create_model_config_eart


from model import create_model

# 导入自定义模块
from model_config import create_model_config
from model import create_model
from dataset import get_data_loaders
from utils import (
    seed_everything, save_checkpoint, load_checkpoint, 
    evaluate_model, visualize_predictions, setup_logger,
    DetectionLoss,
    save_all_dataset_visualizations
)
from loss import create_loss_function
from parsers import parse_args
from train_utils import train_one_epoch
from validate import validate
from print_model import print_model_summary
from save_metrics import save_metrics
from training_plot import plot_training_curves
from log import configure_logger
from backbone_freeze import backbone_freeze
from save_history import save_train_history, save_test_history

from torchinfo import summary
from torchview import draw_graph

from datetime import datetime

def main():
    # 开启PyTorch自动异常检测
    torch.autograd.set_detect_anomaly(True)
    
    args = parse_args()
    args.ablation_mode = 'full'
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model = create_model_config(args, device)

    # 创建模型可视化目录
    os.makedirs('model_visualization', exist_ok=True)
    
    for model_type in ['basic', 'embodied', 'embodied_adv', 'embodied_iiet', 'embodied_eart', 'yolov11', 'yolov7', 'fasterrcnn', 'rtdetr', 'nanodet']:
        args.model_type = model_type
        model = create_model_config(args, device)
        model_stats = summary(model, input_size=(args.batch_size, 3, args.img_size, args.img_size))
        summary_file = os.path.join('model_visualization', f'{args.model_type}.txt')
        
        with open(summary_file, 'w') as f:
            print(model_stats, file=f)
                

if __name__ == "__main__":
    main() 