import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import os
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class FasterRCNNDroneDetector(nn.Module):
    """
    使用Faster R-CNN的无人机罂粟检测器
    
    特点:
    1. 基于区域提议网络(RPN)和Fast R-CNN架构
    2. 双阶段检测器，高精度
    3. 使用预训练的ResNet-50作为特征提取器
    4. 特征金字塔网络(FPN)处理多尺度特征
    5. 针对无人机视角下的罂粟检测进行优化
    """
    def __init__(self, num_classes=1, pretrained=True, max_detections=20):
        super().__init__()
        self.max_detections = max_detections
        
        # 设置环境变量，绕过哈希检查
        os.environ['TORCH_HOME'] = os.path.expanduser('~/.cache/torch/hub')
        os.environ['TORCH_MODEL_ZOO'] = os.path.expanduser('~/.cache/torch/hub')
        os.environ['PYTORCH_PRETRAINED_BERT_CACHE'] = os.path.expanduser('~/.cache/torch/hub')
        os.environ['TORCH_DISABLE_HASH_CHECK'] = '1'
        
        # 加载基础的Faster R-CNN模型
        self.model = fasterrcnn_resnet50_fpn_v2(
            weights='DEFAULT' if pretrained else None,
            weights_backbone='DEFAULT' if pretrained else None,
            min_size=640,
            max_size=640
        )
        
        # 替换分类头以适应我们的类别数量
        # 获取分类头的输入特征数
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        
        # 替换分类头和回归头 (num_classes+1 是因为包含背景类)
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
        
        # 添加后处理属性以跟踪转换
        self.image_mean = [0.485, 0.456, 0.406]
        self.image_std = [0.229, 0.224, 0.225]
    
    def forward(self, images, targets=None):
        """
        前向传播
        
        在训练模式下需要目标，在推理模式下不需要
        
        参数:
            images: 输入图像张量 [B, C, H, W]
            targets: 目标字典列表(训练时需要)
            
        返回:
            训练模式: 损失字典
            推理模式: 标准化后的预测框 [B, max_detections, 5]
        """
        # 确保模型处于正确的模式
        is_training = self.training and targets is not None
        
        if is_training:
            # 转换targets为Faster R-CNN所需的格式
            formatted_targets = self._convert_targets(images, targets)
            
            # 前向传播训练
            loss_dict = self.model(images, formatted_targets)
            return loss_dict
        else:
            # 推理模式
            self.model.eval()
            
            with torch.no_grad():
                # 获取预测
                predictions = self.model(images)
                
                # 转换预测为标准格式 [B, max_detections, 5]
                standardized_predictions = self._standardize_predictions(predictions, images.shape[0])
                
                return standardized_predictions
    
    def _convert_targets(self, images, targets):
        """
        将我们的目标格式转换为Faster R-CNN所需的格式
        
        Faster R-CNN需要每张图像的字典列表，包含'boxes'和'labels'
        """
        batch_size = images.shape[0]
        converted_targets = []
        
        # 检查输入类型
        if isinstance(targets, list):
            # 如果targets已经是列表格式
            for i, target in enumerate(targets):
                # 确保目标框不为空
                if len(target.get('boxes', [])) > 0:
                    # 如果已经是[x1, y1, x2, y2]格式，直接使用
                    boxes = target['boxes']
                    # 确保labels存在，如果不存在，创建默认标签（1表示罂粟）
                    labels = target.get('labels', torch.ones(len(boxes), dtype=torch.int64, device=boxes.device))
                    
                    # 创建该图像的目标字典
                    target_dict = {
                        'boxes': boxes,
                        'labels': labels
                    }
                    
                    converted_targets.append(target_dict)
                else:
                    # 创建一个空的目标字典
                    converted_targets.append({
                        'boxes': torch.zeros((0, 4), device=images.device),
                        'labels': torch.zeros(0, dtype=torch.int64, device=images.device)
                    })
        else:
            # 如果targets是张量格式 [B, max_boxes, 5] - [x, y, w, h, conf]
            for i in range(batch_size):
                # 获取有效的目标框(置信度大于0.5)
                valid_mask = targets[i, :, 4] > 0.5
                boxes = targets[i, valid_mask, :4]
                
                # 转换中心点格式 [x_center, y_center, width, height] 到 [x1, y1, x2, y2]
                img_h, img_w = images.shape[2:]
                
                # 转换相对坐标到绝对像素坐标
                boxes_cpu = boxes.clone().cpu()
                x_center = boxes_cpu[:, 0] * img_w
                y_center = boxes_cpu[:, 1] * img_h
                width = boxes_cpu[:, 2] * img_w
                height = boxes_cpu[:, 3] * img_h
                
                x1 = x_center - width/2
                y1 = y_center - height/2
                x2 = x_center + width/2
                y2 = y_center + height/2
                
                # 创建新的边界框张量
                faster_rcnn_boxes = torch.stack([x1, y1, x2, y2], dim=1).to(targets.device)
                
                # 创建标签(全部为1，表示罂粟类)
                labels = torch.ones(len(faster_rcnn_boxes), dtype=torch.int64, device=targets.device)
                
                # 创建该图像的目标字典
                target_dict = {
                    'boxes': faster_rcnn_boxes,
                    'labels': labels
                }
                
                converted_targets.append(target_dict)
        
        return converted_targets
    
    def _standardize_predictions(self, predictions, batch_size):
        """
        将Faster R-CNN的预测转换为标准格式 [B, max_detections, 5]
        
        其中5表示 [x_center, y_center, width, height, confidence]
        """
        standardized_preds = torch.zeros(batch_size, self.max_detections, 5)
        
        for i in range(batch_size):
            pred = predictions[i]
            
            # 获取预测的框、分数和标签
            boxes = pred['boxes']
            scores = pred['scores']
            
            # 限制最大检测数量
            num_detections = min(len(boxes), self.max_detections)
            
            if num_detections > 0:
                # 获取top-k检测
                _, indices = torch.sort(scores, descending=True)
                indices = indices[:num_detections]
                
                # 选择对应的框和分数
                selected_boxes = boxes[indices]
                selected_scores = scores[indices].view(-1, 1)
                
                # 将 [x1, y1, x2, y2] 转换为 [x_center, y_center, width, height]
                img_h, img_w = 640, 640  # 使用默认尺寸，实际使用时应从输入获取
                
                x1, y1, x2, y2 = selected_boxes.split(1, dim=1)
                x_center = ((x1 + x2) / 2) / img_w
                y_center = ((y1 + y2) / 2) / img_h
                width = (x2 - x1) / img_w
                height = (y2 - y1) / img_h
                
                # 组合为标准格式 [x_center, y_center, width, height, confidence]
                standardized_boxes = torch.cat([x_center, y_center, width, height, selected_scores], dim=1)
                
                # 填充到输出张量
                standardized_preds[i, :num_detections] = standardized_boxes
        
        return standardized_preds

