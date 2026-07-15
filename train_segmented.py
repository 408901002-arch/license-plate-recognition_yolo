"""
生成合成车牌 -> 字符分割 -> CNN训练
直接模拟推理管道的输入分布
"""
import os, sys, cv2, numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import random

PROJECT_DIR = r'C:\plate_yolo'
sys.path.insert(0, PROJECT_DIR)

from generate_data import create_single_plate, augment_plate, CHAR_MAP, CHINESE_LIST, load_char_images
from utils.char_segmentation import correct_skew, remove_border, segment_characters, refine_character

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}")

# 反向映射: id -> char
ID_TO_CHAR = {}
for ch, cid in CHAR_MAP.items():
    ID_TO_CHAR[cid] = ch

# ========== 1. 生成训练数据 ==========

def generate_segmented_chars(char_db, num_plates=5000, task='province'):
    """
    生成合成车牌 -> 分割字符 -> 返回 (char_img_28x16_binary, label) 列表
    只保留分割后能正确对应到原始标签的字符
    """
    data = []
    target_classes = list(range(8)) if task == 'province' else list(range(36))
    class_counts = {c: 0 for c in target_classes}
    min_per_class = 300

    for i in range(num_plates):
        if i % 500 == 0:
            print(f"  生成中 {i}/{num_plates}...")
            for c in target_classes:
                if class_counts[c] > 0:
                    pass

        try:
            plate, boxes, plate_text = create_single_plate(char_db)
            plate, boxes = augment_plate(plate, boxes)

            # 用推理管道分割字符
            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
            # simulate correct_skew + remove_border
            chars, regions, _ = segment_characters(plate)

            if len(chars) != len(plate_text):
                # 分割出的字符数与文本长度不符，跳过
                continue

            if len(chars) < 4:
                continue

            # 匹配每个分割出的字符到正确标签
            for j, ch_img in enumerate(chars):
                if j >= len(plate_text):
                    break
                ch = plate_text[j]
                if ch not in CHAR_MAP:
                    continue
                cls_id = CHAR_MAP[ch]

                if task == 'province' and cls_id >= 8:
                    continue
                elif task == 'alphanum' and cls_id < 8:
                    continue

                # 已够数则跳过
                if class_counts[cls_id if task == 'province' else cls_id] >= min_per_class:
                    continue

                # refine + otsu (同predict_char)
                refined = refine_character(ch_img)
                _, binary = cv2.threshold(refined, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                # 验证: 不是空白图
                white_pct = np.mean(binary > 128) * 100
                if white_pct < 3 or white_pct > 70:
                    continue

                data.append((binary.copy(), cls_id))
                class_counts[cls_id if task == 'province' else cls_id] += 1

        except Exception as e:
            continue

        # 提前结束
        all_done = all(class_counts[c] >= min_per_class for c in target_classes)
        if all_done:
            print(f"  所有类别达到 {min_per_class} 张，提前结束 (plate #{i})")
            break

    print(f"  生成完成: {len(data)} 个字符")
    for c in target_classes:
        count = class_counts[c]
        ch_str = ID_TO_CHAR.get(c, str(c))
        print(f"    {ch_str} (cls {c}): {count} 张")
    return data


class SegCharDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, label = self.data[idx]
        # img is already 28x16 binary (0 or 255)
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, label


class CharCNN(nn.Module):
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


def train_model(model, train_loader, val_loader, model_name, num_epochs=50):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_acc = 0.0
    patience = 10
    no_improve = 0

    model_dir = os.path.join(PROJECT_DIR, 'models', 'cnn_models')
    os.makedirs(model_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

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
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = val_correct / val_total
        scheduler.step()

        print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
              f"Loss: {train_loss/len(train_loader):.4f}, "
              f"Train: {train_acc:.4f}, Val: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(model_dir, f'{model_name}.pth'))
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"  Early stopping, best val_acc={best_acc:.4f}")
            break

    return best_acc


def main():
    print("=" * 60)
    print("加载字符图片库...")
    char_db = load_char_images()

    # ===== 省份模型 =====
    print("\n" + "=" * 60)
    print("生成省份字符训练数据 (分割后)")
    print("=" * 60)
    prov_data = generate_segmented_chars(char_db, num_plates=3000, task='province')

    if len(prov_data) < 100:
        print(f"省份数据太少 ({len(prov_data)})，无法训练")
        return

    random.shuffle(prov_data)
    val_split = int(len(prov_data) * 0.15)
    prov_train_data = prov_data[val_split:]
    prov_val_data = prov_data[:val_split]

    prov_train_ds = SegCharDataset(prov_train_data)
    prov_val_ds = SegCharDataset(prov_val_data)

    # 加权采样
    labels = [l for _, l in prov_train_data]
    counts = torch.bincount(torch.tensor(labels), minlength=8)
    weights = 1.0 / (counts.float() + 1e-6)
    sample_weights = [weights[l].item() for l in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(prov_train_ds, batch_size=64, sampler=sampler)
    val_loader = DataLoader(prov_val_ds, batch_size=64, shuffle=False)

    print(f"\n省份: 训练 {len(prov_train_data)}, 验证 {len(prov_val_data)}")
    counts_str = ", ".join([f"{CHINESE_LIST[i]}:{int(counts[i])}" for i in range(8)])
    print(f"  各类别: {counts_str}")

    model_prov = CharCNN(8)
    best_prov = train_model(model_prov, train_loader, val_loader, 'province_model', num_epochs=40)

    # ===== 字母数字模型 =====
    print("\n" + "=" * 60)
    print("生成字母数字字符训练数据 (分割后)")
    print("=" * 60)
    alnum_data = generate_segmented_chars(char_db, num_plates=8000, task='alphanum')

    if len(alnum_data) < 100:
        print(f"字母数字数据太少 ({len(alnum_data)})，无法训练")
        return

    random.shuffle(alnum_data)
    val_split = int(len(alnum_data) * 0.15)
    alnum_train_data = alnum_data[val_split:]
    alnum_val_data = alnum_data[:val_split]

    alnum_train_ds = SegCharDataset(alnum_train_data)
    alnum_val_ds = SegCharDataset(alnum_val_data)

    labels = [l for _, l in alnum_train_data]
    counts = torch.bincount(torch.tensor(labels), minlength=36)
    weights = 1.0 / (counts.float() + 1e-6)
    sample_weights = [weights[l].item() for l in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(alnum_train_ds, batch_size=64, sampler=sampler)
    val_loader = DataLoader(alnum_val_ds, batch_size=64, shuffle=False)

    print(f"\n字母数字: 训练 {len(alnum_train_data)}, 验证 {len(alnum_val_data)}")

    model_alnum = CharCNN(36)
    best_alnum = train_model(model_alnum, train_loader, val_loader, 'alphanum_model', num_epochs=40)

    # ===== 完成 =====
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"  省份模型准确率: {best_prov:.4f}")
    print(f"  字母数字模型准确率: {best_alnum:.4f}")


if __name__ == '__main__':
    main()
