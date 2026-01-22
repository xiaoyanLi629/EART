#!/bin/bash

# 检查conda是否已安装
if ! command -v conda &> /dev/null; then
    echo "错误: 未找到conda命令。请先安装Anaconda或Miniconda。"
    exit 1
fi

# 创建conda环境
echo "正在创建poppy环境..."
conda env create -f environment.yml

# 检查环境创建是否成功
if [ $? -ne 0 ]; then
    echo "环境创建失败，请检查环境配置文件。"
    exit 1
fi

echo "环境创建成功！"
echo "使用以下命令激活环境:"
echo "conda activate poppy"
echo ""
echo "然后您可以运行如下命令开始训练模型:"
echo "python ViT_model/train.py --model_type basic --epochs 1"
echo ""
echo "或使用具身智能高级模型:"
echo "python ViT_model/train.py --model_type embodied_adv --epochs 1" 