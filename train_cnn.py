"""
改进版训练脚本 — 修复训练/推理输入不一致问题
关键修改:
  1. 训练时也做 OTSU 二值化，与 predict_char() 一致
  2. 为少数类生成合成数据，缓解类别不均衡
  3. 更强的数据增强 (透视、噪声、模糊、腐蚀)
  4. CosineAnnealing + EarlyStopping
"""
import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import random
import math

# ---------- 路径配置 ----------
DATA_ROOT = r'C:\Users\123\Desktop\接单-但为君故\数据集\5 车牌识别\train_images\training-set'
PROJECT_DIR = r'C:\plate_yolo'
MODEL_DIR = os.path.join(PROJECT_DIR, 'models', 'cnn_models')
os.makedirs(MODEL_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CHINESE_LIST = ['京', '津', '沪', '渝', '苏', '浙', '皖', '闽']
CHINESE_MAP = {i: ch for i, ch in enumerate(CHINESE_LIST)}

class SynDataset(Dataset):
    """包装合成数据为 Dataset"""
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img, label = self.data[idx]
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, label

# ========== 字符CNN模型 ==========

class CharCNN(nn.Module):
    """与 model.py 完全一致的结构"""
    def __init__(self, num_classes):
        super(CharCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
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


# ========== 训练数据集 (带OTSU匹配) ==========

def load_char_images():
    """加载所有字符图片"""
    import glob
    char_db = {}

    # 省份汉字 (chinese-characters/0 ~ 7)
    ch_dir = os.path.join(DATA_ROOT, 'chinese-characters')
    for label_idx in range(8):
        class_dir = os.path.join(ch_dir, str(label_idx))
        if os.path.isdir(class_dir):
            files = glob.glob(os.path.join(class_dir, '*.jpg')) + \
                    glob.glob(os.path.join(class_dir, '*.png')) + \
                    glob.glob(os.path.join(class_dir, '*.bmp'))
            if files:
                char_db[('province', label_idx)] = files

    # 数字 (0/ ~ 9/)
    for d in range(10):
        class_dir = os.path.join(DATA_ROOT, str(d))
        if os.path.isdir(class_dir):
            files = glob.glob(os.path.join(class_dir, '*.jpg')) + \
                    glob.glob(os.path.join(class_dir, '*.png')) + \
                    glob.glob(os.path.join(class_dir, '*.bmp'))
            if files:
                char_db[('digit', d)] = files

    # 字母 (letters/10 ~ 35)
    letters_dir = os.path.join(DATA_ROOT, 'letters')
    for i in range(10, 36):
        class_dir = os.path.join(letters_dir, str(i))
        if os.path.isdir(class_dir):
            files = glob.glob(os.path.join(class_dir, '*.jpg')) + \
                    glob.glob(os.path.join(class_dir, '*.png')) + \
                    glob.glob(os.path.join(class_dir, '*.bmp'))
            if files:
                char_db[('letter', i)] = files

    return char_db


def augment_char_img(img):
    """
    对单字符灰度图做增强，模拟真实分割后的字符图像
    重点模拟分割输出: 松边框、边缘噪声、定位偏差
    """
    h, w = img.shape

    # 1. 随机扩展边框 (模拟分割框太松，字符周围有背景)
    if random.random() < 0.7:
        pad_h = random.randint(2, max(4, h//4))
        pad_w = random.randint(2, max(4, w//4))
        val = random.choice([0, 255])  # 有时黑底有时白底
        img = cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=val)
        h, w = img.shape

    # 2. 随机透视 (模拟分割角度偏差)
    if random.random() < 0.5 and h > 20 and w > 20:
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        offset = min(h, w) * random.uniform(0, 0.05)
        pts2 = np.float32([
            [random.uniform(0, offset), random.uniform(0, offset)],
            [w - random.uniform(0, offset), random.uniform(0, offset)],
            [random.uniform(0, offset), h - random.uniform(0, offset)],
            [w - random.uniform(0, offset), h - random.uniform(0, offset)],
        ])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 3. 随机高斯模糊
    if random.random() < 0.3:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 4. 随机亮度/对比度 (更大幅度)
    if random.random() < 0.6:
        alpha = random.uniform(0.4, 1.6)
        beta = random.randint(-30, 30)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # 5. 随机噪声 (更大幅度)
    if random.random() < 0.5:
        noise = np.random.randint(0, 25, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)

    # 6. 随机膨胀/腐蚀 (模拟分割边缘不齐)
    if random.random() < 0.5:
        k_size = random.choice([2, 3, 4])
        kernel = np.ones((k_size, k_size), np.uint8)
        op = random.choice(['erode', 'dilate', 'open', 'close'])
        if op == 'erode':
            img = cv2.erode(img, kernel, iterations=1)
        elif op == 'dilate':
            img = cv2.dilate(img, kernel, iterations=1)
        elif op == 'open':
            img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        else:
            img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

    # 7. 随机小旋转 (更大幅度)
    if random.random() < 0.4:
        angle = random.uniform(-12, 12)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 8. 随机裁剪一部分 (模拟分割不完整)
    if random.random() < 0.2 and h > 15 and w > 10:
        crop_h = random.randint(2, max(2, h//6))
        crop_w = random.randint(2, max(2, w//6))
        side = random.choice(['top', 'bottom', 'left', 'right'])
        if side == 'top':
            img = img[crop_h:, :]
        elif side == 'bottom':
            img = img[:-crop_h, :]
        elif side == 'left':
            img = img[:, crop_w:]
        else:
            img = img[:, :-crop_w]

    return img


class OtsuCharDataset(Dataset):
    """
    字符数据集 — 训练时做 OTSU 二值化，与 predict_char() 一致
    同时做数据增强
    """
    def __init__(self, char_db, task='province'):
        self.samples = []
        if task == 'province':
            for (typ, label), files in char_db.items():
                if typ == 'province':
                    for f in files:
                        self.samples.append((f, label))
        elif task == 'alphanum':
            for (typ, label), files in char_db.items():
                if typ in ('digit', 'letter'):
                    for f in files:
                        self.samples.append((f, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # 用 PIL 读取（支持中文路径）
        try:
            pil_img = Image.open(path).convert('L')
            img = np.array(pil_img, dtype=np.uint8)
        except Exception:
            img = np.zeros((40, 20), dtype=np.uint8)
        if img.size == 0:
            img = np.zeros((40, 20), dtype=np.uint8)

        # 数据增强
        img = augment_char_img(img)

        # 统一尺寸
        img = cv2.resize(img, (16, 28))

        # ---- 关键: 与 predict_char() 一致的 OTSU 二值化 ----
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 转为 tensor (0~1 float)
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, label


# ========== 生成合成字符数据 ==========

def generate_synthetic_chars(char_db, task='province', samples_per_class=500):
    """
    用 create_single_plate 的逻辑生成单字符训练图
    返回 [(img_28x16, label), ...]
    """
    from generate_data import create_single_plate, augment_plate, CHAR_MAP, CHINESE_LIST

    result = []
    if task == 'province':
        target_classes = list(range(8))
    else:
        # 字母数字模型: 数字(0-9) 和 字母(10-35)
        target_classes = list(range(36))

    # 统计已有样本数
    class_counts = {}
    for (typ, label), files in char_db.items():
        if task == 'province' and typ == 'province':
            class_counts[label] = len(files)
        elif task == 'alphanum' and typ in ('digit', 'letter'):
            class_counts[label] = len(files)

    for cls_id in target_classes:
        existing = class_counts.get(cls_id, 0)
        # 只对少于 samples_per_class 的类生成合成数据
        needed = max(0, samples_per_class - existing)
        if needed <= 0:
            continue

        # 找到这个类对应的字符
        char_ch = None
        if task == 'province':
            char_ch = CHINESE_LIST[cls_id]
        elif cls_id < 10:
            char_ch = str(cls_id)
        else:
            char_ch = chr(ord('A') + cls_id - 10)

        # 生成包含该字符的随机车牌，然后提取该字符
        for _ in range(min(needed * 2, 2000)):  # 最多生成 2000 张
            if len([x for x in result if x[1] == cls_id]) >= needed:
                break
            try:
                plate, boxes, text = create_single_plate(char_db)
                plate, boxes = augment_plate(plate, boxes)

                # 找到目标字符在 text 中的位置
                pos = text.find(char_ch)
                if pos < 0:
                    continue
                if pos >= len(boxes):
                    continue

                # 从 boxes 获取坐标
                cls_id_box, cx, cy, w_norm, h_norm = boxes[pos]
                ph, pw = plate.shape[:2]
                x = int((cx - w_norm / 2) * pw)
                y = int((cy - h_norm / 2) * ph)
                cw = int(w_norm * pw)
                ch = int(h_norm * ph)

                if cw < 5 or ch < 5:
                    continue

                # 裁剪字符
                char_crop = plate[y:y+ch, x:x+cw]
                gray = cv2.cvtColor(char_crop, cv2.COLOR_BGR2GRAY)

                # 增强
                gray = augment_char_img(gray)

                # 统一尺寸
                gray = cv2.resize(gray, (16, 28))

                # OTSU 二值化
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                result.append((binary, cls_id))
            except Exception:
                continue

        print(f"  类别 {cls_id} ({char_ch}): 已有 {existing}, 生成 {len([x for x in result if x[1] == cls_id])} 合成样本")

    return result


# ========== 训练函数 ==========

def train_model(model, train_loader, val_loader, model_name, num_epochs=80):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_acc = 0.0
    best_epoch = 0
    patience = 15
    no_improve = 0

    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_acc = train_correct / train_total

        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        class_correct = {}
        class_total = {}
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                # 总体准确率
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                # 每个类别的准确率
                for l, p in zip(labels.cpu(), predicted.cpu()):
                    l_item = l.item()
                    p_item = p.item()
                    if l_item not in class_total:
                        class_total[l_item] = 0
                        class_correct[l_item] = 0
                    class_total[l_item] += 1
                    if l_item == p_item:
                        class_correct[l_item] += 1

        val_acc = val_correct / val_total
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']

        print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
              f"Loss: {train_loss/len(train_loader):.4f}, "
              f"Train: {train_acc:.4f}, Val: {val_acc:.4f}, "
              f"LR: {lr:.2e}")

        # 每个 epoch 打印最差的 3 个类别
        if class_total:
            acc_by_class = [(cls, class_correct.get(cls, 0) / class_total[cls])
                           for cls in class_total]
            acc_by_class.sort(key=lambda x: x[1])
            if acc_by_class[0][1] < 0.8 and (epoch + 1) % 10 == 0:
                worst = acc_by_class[:3]
                worst_str = ", ".join([f"cls{cls}={acc:.2f}" for cls, acc in worst])
                print(f"    最差类别: {worst_str}")

        # 保存最佳
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            model_path = os.path.join(MODEL_DIR, f'{model_name}.pth')
            torch.save(model.state_dict(), model_path)
        else:
            no_improve += 1

        # Early stopping
        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch+1}, best val_acc={best_acc:.4f} @ epoch {best_epoch+1}")
            break

    return best_acc


def build_loaders(dataset, val_split=0.15, num_classes=None):
    """构建带加权采样的训练/验证 DataLoader"""
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 类别权重
    train_labels = [dataset[i][1] for i in train_ds.indices]
    counts = torch.bincount(torch.tensor(train_labels), minlength=num_classes or (max(train_labels)+1))
    weights = 1.0 / (counts.float() + 1e-6)
    sample_weights = [weights[l].item() for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    return train_loader, val_loader, train_size, val_size, counts


def main():
    print(f"设备: {DEVICE}")
    print("=" * 60)

    # 1. 加载真实数据
    print("加载真实字符图片...")
    char_db = load_char_images()

    # 统计各类别数量
    for (typ, label), files in sorted(char_db.items()):
        if typ == 'province':
            ch = CHINESE_LIST[label]
            print(f"  省份 {ch} (cls {label}): {len(files)} 张")
    for (typ, label), files in sorted(char_db.items()):
        if typ == 'digit':
            print(f"  数字 {label} (cls {label}): {len(files)} 张")
    for (typ, label), files in sorted(char_db.items()):
        if typ == 'letter':
            ch = chr(ord('A') + label - 10)
            print(f"  字母 {ch} (cls {label}): {len(files)} 张")

    # ===== 训练省份模型 =====
    print("\n" + "=" * 60)
    print("训练省份识别模型 (8类)")
    print("=" * 60)

    prov_dataset = OtsuCharDataset(char_db, task='province')
    prov_train_loader, prov_val_loader, train_sz, val_sz, counts = build_loaders(prov_dataset, num_classes=8)
    counts_str = ", ".join([f"{CHINESE_LIST[i]}:{int(counts[i])}" for i in range(8)])
    print(f"省份: 训练 {train_sz}, 验证 {val_sz}")
    print(f"  各类别数量: {counts_str}")

    model_prov = CharCNN(8)
    best_prov = train_model(model_prov, prov_train_loader, prov_val_loader, 'province_model')
    print(f"\n省份模型最佳验证准确率: {best_prov:.4f}")

    # ===== 训练字母数字模型 =====
    print("\n" + "=" * 60)
    print("训练字母数字识别模型 (36类)")
    print("=" * 60)

    alnum_dataset = OtsuCharDataset(char_db, task='alphanum')
    alnum_train_loader, alnum_val_loader, train_sz, val_sz, _ = build_loaders(alnum_dataset, num_classes=36)
    print(f"字母数字: 训练 {train_sz}, 验证 {val_sz}")

    model_alnum = CharCNN(36)
    best_alnum = train_model(model_alnum, alnum_train_loader, alnum_val_loader, 'alphanum_model')
    print(f"\n字母数字模型最佳验证准确率: {best_alnum:.4f}")

    # ===== 完成 =====
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"  省份模型: {os.path.join(MODEL_DIR, 'province_model.pth')} (acc={best_prov:.4f})")
    print(f"  字母数字: {os.path.join(MODEL_DIR, 'alphanum_model.pth')} (acc={best_alnum:.4f})")


if __name__ == '__main__':
    main()
