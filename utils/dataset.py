"""
数据集加载工具
车牌字符识别数据集加载
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

# 类别映射
DIGITS = list(range(10))  # 0-9
LETTERS = list(range(10, 36))  # 10-35 映射 A-Z
CHINESE_CLASSES = 8  # 省份汉字8类

LETTER_MAP = {i: chr(ord('A') + (i - 10)) for i in range(10, 36)}
DIGIT_MAP = {i: str(i) for i in range(10)}
CHINESE_MAP = {
    0: '京', 1: '津', 2: '沪', 3: '渝',
    4: '苏', 5: '浙', 6: '皖', 7: '闽'
}

def get_alphanumeric_mapping():
    """获取字母数字映射表"""
    mapping = {}
    for i in range(10):
        mapping[i] = str(i)
    for i in range(10, 36):
        mapping[i] = chr(ord('A') + (i - 10))
    return mapping

class ProvinceDataset(Dataset):
    """省份汉字数据集（8类）"""
    def __init__(self, data_root, transform=None):
        self.data_root = os.path.join(data_root, 'chinese-characters')
        self.transform = transform
        self.samples = []
        self.classes = []
        for i in range(CHINESE_CLASSES):
            class_dir = os.path.join(self.data_root, str(i))
            if not os.path.isdir(class_dir):
                continue
            self.classes.append(i)
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((os.path.join(class_dir, fname), i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')
        img = img.resize((16, 28))
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0)
        return img, label


class AlphanumericDataset(Dataset):
    """字母数字数据集（0-9数字 + A-Z字母 = 36类）"""
    def __init__(self, data_root, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.samples = []
        self.classes = []

        # 数字: root/0 - root/9
        for i in range(10):
            class_dir = os.path.join(data_root, str(i))
            if not os.path.isdir(class_dir):
                continue
            self.classes.append(i)
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((os.path.join(class_dir, fname), i))

        # 字母: letters/10 - letters/35
        for i in range(10, 36):
            class_dir = os.path.join(data_root, 'letters', str(i))
            if not os.path.isdir(class_dir):
                continue
            self.classes.append(i)
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((os.path.join(class_dir, fname), i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')  # 灰度
        img = img.resize((16, 28))  # 统一为28x16
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0)
        return img, label


def get_data_loaders(data_root, batch_size=64, val_split=0.2):
    """获取省份和字母数字的数据加载器"""
    # 省份数据集
    prov_dataset = ProvinceDataset(data_root)
    alnum_dataset = AlphanumericDataset(data_root)

    # 划分训练集/测试集
    prov_len = len(prov_dataset)
    alnum_len = len(alnum_dataset)
    prov_val_len = int(prov_len * val_split)
    alnum_val_len = int(alnum_len * val_split)

    prov_train, prov_val = torch.utils.data.random_split(
        prov_dataset, [prov_len - prov_val_len, prov_val_len],
        generator=torch.Generator().manual_seed(42)
    )
    alnum_train, alnum_val = torch.utils.data.random_split(
        alnum_dataset, [alnum_len - alnum_val_len, alnum_val_len],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader_prov = DataLoader(prov_train, batch_size=batch_size, shuffle=True)
    val_loader_prov = DataLoader(prov_val, batch_size=batch_size, shuffle=False)

    train_loader_alnum = DataLoader(alnum_train, batch_size=batch_size, shuffle=True)
    val_loader_alnum = DataLoader(alnum_val, batch_size=batch_size, shuffle=False)

    return {
        'province': (train_loader_prov, val_loader_prov, CHINESE_CLASSES),
        'alphanum': (train_loader_alnum, val_loader_alnum, 36)
    }
