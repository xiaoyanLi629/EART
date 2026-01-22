import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings

# 抑制警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Unexpected key\(s\) in state_dict.*")
warnings.filterwarnings("ignore", message=".*Missing key\(s\) in state_dict.*")
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"  # 禁用albumentations更新检查

class PoppyDataset(Dataset):
    def __init__(self, root_dir, image_size=384, mode='train', max_boxes=20, transform=None, seed=42):
        """
        罂粟花检测数据集
        
        参数:
            root_dir (str): 包含images和labels文件夹的根目录
            image_size (int): 调整图像大小
            mode (str): 'train'或'test'
            max_boxes (int): 每张图像最多的边界框数量
            transform: albumentations增强
            seed (int): 随机种子，确保数据集划分一致性
        """
        self.root_dir = root_dir
        self.image_size = image_size
        self.mode = mode
        self.max_boxes = max_boxes
        self.transform = transform
        self.seed = seed
        
        self.images_dir = os.path.join(root_dir, mode, 'images')
        self.labels_dir = os.path.join(root_dir, mode, 'labels')
        
        # 获取所有图像路径并排序，确保一致性
        all_image_paths = sorted(glob.glob(os.path.join(self.images_dir, '*.jpg')))
        
        # 只保留有对应标签文件的图像
        self.image_paths = []
        for img_path in all_image_paths:
            img_basename = os.path.basename(img_path)
            label_path = os.path.join(self.labels_dir, os.path.splitext(img_basename)[0] + '.txt')
            if os.path.exists(label_path):
                self.image_paths.append(img_path)
        
        # 设置基本变换
        if self.transform is None:
            if mode == 'train':
                self.transform = A.Compose([
                    A.Resize(height=image_size, width=image_size),
                    A.HorizontalFlip(p=0.5),
                    A.RandomBrightnessContrast(p=0.2),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
            else:
                self.transform = A.Compose([
                    A.Resize(height=image_size, width=image_size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # 加载图像
        img_path = self.image_paths[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 获取标签路径
        img_basename = os.path.basename(img_path)
        label_path = os.path.join(self.labels_dir, os.path.splitext(img_basename)[0] + '.txt')
        
        # 加载标签（YOLO格式的边界框）
        bboxes = []
        class_labels = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    values = line.strip().split()
                    if len(values) == 5:  # class, x, y, w, h
                        class_id = int(values[0])
                        x_center = float(values[1])
                        y_center = float(values[2])
                        width = float(values[3])
                        height = float(values[4])
                        
                        # 确保边界框坐标在0到1范围内
                        x_center = max(0.001, min(0.999, x_center))
                        y_center = max(0.001, min(0.999, y_center))
                        width = max(0.001, min(0.999, width))
                        height = max(0.001, min(0.999, height))
                        
                        # 确保边界框不会超出图像边界
                        width = min(width, 2 * min(x_center, 1 - x_center))
                        height = min(height, 2 * min(y_center, 1 - y_center))
                        
                        bboxes.append([x_center, y_center, width, height])
                        class_labels.append(class_id)
        
        # 应用数据增强
        transformed = self.transform(image=img, bboxes=bboxes, class_labels=class_labels)
        img = transformed['image']
        bboxes = transformed['bboxes']
        class_labels = transformed['class_labels']
        
        # 填充或截断边界框，使其数量为固定值
        target_boxes = torch.zeros((self.max_boxes, 5))  # [x, y, w, h, class]
        
        if len(bboxes) > 0:
            if len(bboxes) > self.max_boxes:
                # 随机选择max_boxes个边界框
                indices = random.sample(range(len(bboxes)), self.max_boxes)
                bboxes = [bboxes[i] for i in indices]
                class_labels = [class_labels[i] for i in indices]
                
            for i, (bbox, class_id) in enumerate(zip(bboxes, class_labels)):
                if i < self.max_boxes:
                    x_center, y_center, width, height = bbox
                    target_boxes[i, 0] = x_center  # x center
                    target_boxes[i, 1] = y_center  # y center
                    target_boxes[i, 2] = width     # width
                    target_boxes[i, 3] = height    # height
                    target_boxes[i, 4] = 1.0       # confidence: 1表示有对象
                    
        return {
            'image': img,
            'boxes': target_boxes,
            'path': img_path
        }

def get_data_loaders(data_dir, batch_size=16, img_size=384, max_boxes=20, num_workers=4, seed=42, test_ratio=0.2):
    """
    创建训练和测试数据加载器
    
    参数:
        data_dir (str): 数据根目录
        batch_size (int): 批次大小
        img_size (int): 图像大小
        max_boxes (int): 每张图像最多的边界框数量
        num_workers (int): 数据加载线程数
        seed (int): 随机种子，确保数据集划分的一致性
        test_ratio (float): 测试集比例（如果使用自定义分割）
        
    返回:
        train_loader, test_loader
    """
    # 设置随机种子确保可重现性
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 检查是否是uav_dataset目录
    is_uav_dataset = data_dir.endswith('uav_dataset') or os.path.basename(data_dir) == 'uav_dataset'
    
    # 创建数据集
    train_dataset = PoppyDataset(
        root_dir=data_dir,
        image_size=img_size,
        mode='train',
        max_boxes=max_boxes,
        seed=seed
    )
    
    test_dataset = PoppyDataset(
        root_dir=data_dir,
        image_size=img_size,
        mode='test',
        max_boxes=max_boxes,
        seed=seed
    )
    
    if is_uav_dataset:
        print(f"\nUAV数据集选择说明:")
        print(f"使用{data_dir}/train目录下的图像作为训练集")
        print(f"使用{data_dir}/test目录下的图像作为测试集")
    else:
        print(f"\n测试集选择说明:")
        print(f"默认使用data_dir/test目录下的图像作为测试集")
        print(f"这些测试图像是预先分好的，不是随机选择的")
        print(f"每次运行时使用的测试集是一致的")
    
    print(f"训练集大小: {len(train_dataset)}张图像")
    print(f"测试集大小: {len(test_dataset)}张图像\n")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader

# 测试代码
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    def show_sample(sample):
        image = sample['image']
        boxes = sample['boxes']
        path = sample['path']
        
        print(f"Image path: {path}")
        print(f"Image shape: {image.shape}")
        print(f"Boxes shape: {boxes.shape}")
        
        # 将图像转换回numpy格式以进行显示
        img_np = image.permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(img_np)
        
        height, width = image.shape[1:3]
        
        # 画出边界框
        for box in boxes:
            x, y, w, h, conf = box.numpy()
            if conf > 0.1:  # 只绘制高置信度的盒子
                x1 = int((x - w/2) * width)
                y1 = int((y - h/2) * height)
                x2 = int((x + w/2) * width)
                y2 = int((y + h/2) * height)
                
                plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, 
                                               fill=False, edgecolor='r', linewidth=2))
        
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    # 测试数据集读取
    print("\n---标准数据集测试---")
    try:
        dataset = PoppyDataset(root_dir="../data", mode="train")
        sample = dataset[0]
        print(f"成功加载标准数据集，包含 {len(dataset)} 张图像")
        # show_sample(sample)  # 取消注释查看示例图像
    except Exception as e:
        print(f"加载标准数据集失败: {e}")
    
    # 测试UAV数据集读取
    print("\n---UAV数据集测试---")
    try:
        uav_dataset = PoppyDataset(root_dir="../uav_dataset", mode="train")
        uav_sample = uav_dataset[0]
        print(f"成功加载UAV数据集，训练集包含 {len(uav_dataset)} 张图像")
        
        uav_test_dataset = PoppyDataset(root_dir="../uav_dataset", mode="test")
        print(f"UAV测试集包含 {len(uav_test_dataset)} 张图像")
        # show_sample(uav_sample)  # 取消注释查看示例图像
    except Exception as e:
        print(f"加载UAV数据集失败: {e}")
    
    # 测试数据加载器
    print("\n---数据加载器测试---")
    try:
        train_loader, test_loader = get_data_loaders("../data")
        print(f"标准数据集:")
        print(f"  训练集大小: {len(train_loader.dataset)} 张图像")
        print(f"  测试集大小: {len(test_loader.dataset)} 张图像")
        print(f"  训练批次数: {len(train_loader)}")
        print(f"  测试批次数: {len(test_loader)}")
    except Exception as e:
        print(f"加载标准数据集加载器失败: {e}")
    
    try:
        uav_train_loader, uav_test_loader = get_data_loaders("../uav_dataset")
        print(f"\nUAV数据集:")
        print(f"  训练集大小: {len(uav_train_loader.dataset)} 张图像")
        print(f"  测试集大小: {len(uav_test_loader.dataset)} 张图像")
        print(f"  训练批次数: {len(uav_train_loader)}")
        print(f"  测试批次数: {len(uav_test_loader)}")
    except Exception as e:
        print(f"加载UAV数据集加载器失败: {e}") 