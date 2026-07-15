"""
CNN模型定义
两个网络结构相同，仅输出层神经元数不同
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharCNN(nn.Module):
    """字符识别CNN
    结构: Conv1(32@3x3) -> Pool(2x2) -> Conv2(64@3x3) -> Pool(2x2) -> FC(128) -> FC(num_classes)
    输入: (1, 28, 16)  输出: num_classes
    """
    def __init__(self, num_classes):
        super(CharCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)

        # 输入 28x16 -> 两次池化 -> 7x4
        self.fc1 = nn.Linear(64 * 7 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def create_province_model():
    """创建省份识别模型（8类）"""
    return CharCNN(8)


def create_alphanum_model():
    """创建字母数字识别模型（36类）"""
    return CharCNN(36)
