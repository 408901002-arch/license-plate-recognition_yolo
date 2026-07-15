"""
合成车牌数据生成器
生成两种训练数据:
  1. 字符检测: 车牌图 + 每个字符的bbox+类别
  2. 车牌检测: 整车图(车牌贴到背景) + 车牌bbox
"""
import os
import sys
import cv2
import numpy as np
from PIL import Image
import random
import shutil

# ---------- 路径配置 ----------
DATA_ROOT = r'C:\Users\123\Desktop\接单-但为君故\数据集\5 车牌识别\train_images\training-set'
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'data')

# ---------- 类别映射 ----------
CHINESE_LIST = ['京', '津', '沪', '渝', '苏', '浙', '皖', '闽']
CHINESE_MAP = {c: i for i, c in enumerate(CHINESE_LIST)}  # 省份: 0-7
DIGIT_MAP = {str(i): i for i in range(10)}  # 0-9
LETTER_MAP = {chr(ord('A')+i): i+10 for i in range(26)}  # A-Z: 10-35

# 完整映射: province 0-7, digit 8-17, letter 18-43
# 实际训练时用独立模型，所以分开存
CHAR_MAP = {}
CHAR_MAP.update(CHINESE_MAP)   # 省份: 0-7
CHAR_MAP.update(DIGIT_MAP)      # 数字: 0-9
CHAR_MAP.update(LETTER_MAP)     # 字母: 10-35


def load_char_images():
    """加载所有字符图片，按类别分组"""
    char_db = {}  # char -> [list of image paths]

    # 加载省份汉字 (chinese-characters/0 ~ 7)
    ch_dir = os.path.join(DATA_ROOT, 'chinese-characters')
    for label_idx, ch in enumerate(CHINESE_LIST):
        class_dir = os.path.join(ch_dir, str(label_idx))
        if os.path.isdir(class_dir):
            files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            if files:
                char_db[ch] = files

    # 加载数字 (0/ ~ 9/)
    for d in range(10):
        class_dir = os.path.join(DATA_ROOT, str(d))
        if os.path.isdir(class_dir):
            files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            if files:
                char_db[str(d)] = files

    # 加载字母 (letters/10 ~ 35)
    letters_dir = os.path.join(DATA_ROOT, 'letters')
    for i in range(10, 36):
        class_dir = os.path.join(letters_dir, str(i))
        if os.path.isdir(class_dir):
            files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            if files:
                char_db[chr(ord('A') + i - 10)] = files

    print(f"[数据] 加载了 {len(char_db)} 个字符类别")
    for ch, files in sorted(char_db.items()):
        print(f"  {repr(ch)}: {len(files)} 张")
    return char_db


def pick_char_image(char_db, char):
    """随机选取某个字符的一张图片，返回灰度图"""
    if char not in char_db:
        return None
    path = random.choice(char_db[char])
    try:
        pil_img = Image.open(path).convert('L')
        img = np.array(pil_img, dtype=np.uint8)
    except Exception:
        return None
    if img.size == 0:
        return None
    # 统一高度到40px，保持宽高比
    h, w = img.shape
    target_h = 40
    scale = target_h / max(h, 1)
    new_w = max(10, int(w * scale))
    img = cv2.resize(img, (new_w, target_h))
    return img


def create_single_plate(char_db, plate_text=None):
    """生成一张车牌图，返回 (plate_img, char_boxes)
    char_boxes: [(cls_id, x, y, w, h), ...] 坐标相对于车牌图
    """
    if plate_text is None:
        province = random.choice(CHINESE_LIST)
        letter = random.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')
        digits = ''.join(random.choices('0123456789ABCDEFGHJKLMNPQRSTUVWXYZ', k=5))
        plate_text = province + letter + digits

    # 车牌参数
    plate_w, plate_h = 440, 120
    plate = np.full((plate_h, plate_w, 3), (105, 25, 5), dtype=np.uint8)  # BGR深蓝

    char_boxes = []
    # 字符间距: 7个字符，总间距5段，边距各一段 = 6段边距
    margin = 15
    char_spacing = 58  # 字符中心间距
    start_x = margin

    for i, ch in enumerate(plate_text):
        char_img = pick_char_image(char_db, ch)
        if char_img is None:
            continue

        # 缩放字符到合适大小
        target_h = 80
        h_orig, w_orig = char_img.shape
        scale = target_h / max(h_orig, 1)
        target_w = max(10, int(w_orig * scale))
        char_resized = cv2.resize(char_img, (target_w, target_h))

        # 垂直居中
        y_offset = (plate_h - target_h) // 2
        x = start_x + i * char_spacing

        # 确保不超出边界
        if x + target_w > plate_w:
            break

        # 粘贴字符（平滑混合，保留抗锯齿）
        char_resized_f = char_resized.astype(np.float32) / 255.0
        for c in range(3):
            channel = plate[y_offset:y_offset+target_h, x:x+target_w, c].astype(np.float32)
            # 字符区域: 白色文字用char值，蓝色背景用原背景
            channel[:] = channel * (1 - char_resized_f) + char_resized * char_resized_f
        plate[y_offset:y_offset+target_h, x:x+target_w] = np.clip(plate[y_offset:y_offset+target_h, x:x+target_w], 0, 255).astype(np.uint8)

        # 记录字符框 (class_id, x_center, y_center, width, height) 归一化到 plate_w, plate_h
        cls_id = CHAR_MAP.get(ch, 0)
        cx = (x + target_w / 2) / plate_w
        cy = (y_offset + target_h / 2) / plate_h
        cw = target_w / plate_w
        cw = min(cw, 0.95)
        ch_norm = target_h / plate_h
        char_boxes.append((cls_id, cx, cy, cw, ch_norm))

    # 加点(第2个字符后)
    dot_x = start_x + 2 * char_spacing
    cv2.circle(plate, (dot_x - 2, plate_h // 2), 4, (255, 255, 255), -1)
    cv2.circle(plate, (dot_x - 2, plate_h // 2), 3, (255, 255, 255), -1)

    return plate, char_boxes, plate_text


def augment_plate(plate, char_boxes):
    """对车牌做数据增强（模拟真实拍摄效果）"""
    h, w = plate.shape[:2]

    # 1. 透视变换 (更大幅度)
    if random.random() < 0.7:
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        offset = w * random.uniform(0.01, 0.08)
        pts2 = np.float32([
            [random.uniform(0, offset), random.uniform(0, offset)],
            [w - random.uniform(0, offset), random.uniform(0, offset)],
            [random.uniform(0, offset), h - random.uniform(0, offset)],
            [w - random.uniform(0, offset), h - random.uniform(0, offset)],
        ])
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        plate = cv2.warpPerspective(plate, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(105, 25, 5))

    # 2. 高斯模糊 (模拟失焦)
    if random.random() < 0.3:
        k = random.choice([3, 5, 7])
        plate = cv2.GaussianBlur(plate, (k, k), 0)

    # 3. 光照渐变 (模拟环境光不均匀)
    if random.random() < 0.5:
        gradient = np.zeros_like(plate, dtype=np.float32)
        for c in range(3):
            base = float(np.mean(plate[:, :, c]))
            for y in range(h):
                factor = 1.0 + random.uniform(-0.3, 0.3) * (y / h)
                gradient[y, :, c] = base * factor
        plate = cv2.addWeighted(plate, 0.7, gradient.astype(np.uint8), 0.3, 0)
        plate = np.clip(plate, 0, 255).astype(np.uint8)

    # 4. 亮度/对比度调整 (更大幅度)
    if random.random() < 0.6:
        alpha = random.uniform(0.5, 1.5)
        beta = random.randint(-30, 30)
        plate = cv2.convertScaleAbs(plate, alpha=alpha, beta=beta)

    # 5. 随机噪声 (模拟传感器噪声)
    if random.random() < 0.3:
        noise = np.random.randint(0, 25, plate.shape, dtype=np.uint8)
        plate = cv2.add(plate, noise)

    # 6. 模拟JPEG压缩伪影
    if random.random() < 0.3:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(50, 85)]
        _, enc = cv2.imencode('.jpg', plate, encode_param)
        plate = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    # 7. 色偏 (模拟不同光照色温)
    if random.random() < 0.3:
        r_scale = random.uniform(0.8, 1.2)
        b_scale = random.uniform(0.8, 1.2)
        plate = plate.astype(np.float32)
        plate[:, :, 2] *= r_scale  # R通道
        plate[:, :, 0] *= b_scale  # B通道
        plate = np.clip(plate, 0, 255).astype(np.uint8)

    return plate, char_boxes


def generate_char_detection_data(char_db, num_samples=1000):
    """生成字符检测训练数据"""
    out_dir = os.path.join(OUTPUT_DIR, 'char_detection')
    img_dir = os.path.join(out_dir, 'images')
    label_dir = os.path.join(out_dir, 'labels')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    # YOLO类别配置文件
    classes = sorted(CHAR_MAP.items(), key=lambda x: x[1])
    with open(os.path.join(out_dir, 'classes.txt'), 'w', encoding='utf-8') as f:
        for ch, cid in classes:
            f.write(f"{cid} {repr(ch)}\n")

    # 数据划分
    split_idx = int(num_samples * 0.8)
    splits = [('train', split_idx), ('val', num_samples - split_idx)]

    for split_name, count in splits:
        split_img_dir = os.path.join(img_dir, split_name)
        split_label_dir = os.path.join(label_dir, split_name)
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_label_dir, exist_ok=True)

        for i in range(count):
            plate, boxes, text = create_single_plate(char_db)
            plate, boxes = augment_plate(plate, boxes)

            fname = f"plate_{i:06d}"
            img_path = os.path.join(split_img_dir, f"{fname}.jpg")
            # 用PIL保存（支持中文路径）
            Image.fromarray(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)).save(img_path, quality=90)

            # YOLO标注格式: cls_id x_center y_center width height
            label_path = os.path.join(split_label_dir, f"{fname}.txt")
            with open(label_path, 'w') as f:
                for cls_id, cx, cy, w_norm, h_norm in boxes:
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w_norm:.6f} {h_norm:.6f}\n")

            if (i+1) % 200 == 0:
                print(f"  [{split_name}] 已生成 {i+1}/{count} 张")

        print(f"[完成] {split_name}: {count} 张")

    # data.yaml（使用相对路径）
    with open(os.path.join(out_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
        names = [ch for ch, cid in classes]
        f.write(f"train: ./images/train\n")
        f.write(f"val: ./images/val\n")
        f.write(f"nc: {len(classes)}\n")
        # 手动写列表，避免repr()加引号
        names_str = "[" + ", ".join(f"'{ch}'" for ch in names) + "]"
        f.write(f"names: {names_str}\n")

    print(f"\n字符检测数据已生成到: {out_dir}")
    return out_dir


# ============ 车牌检测数据 ============

def generate_plate_detection_data(char_db, num_samples=500, bg_dir=None):
    """生成车牌检测训练数据：将车牌贴到背景图上"""
    out_dir = os.path.join(OUTPUT_DIR, 'plate_detection')
    img_dir = os.path.join(out_dir, 'images')
    label_dir = os.path.join(out_dir, 'labels')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    # 简单纯色背景生成
    def make_background(w, h):
        if bg_dir and os.path.isdir(bg_dir) and random.random() < 0.5:
            bgs = [f for f in os.listdir(bg_dir) if f.lower().endswith(('.jpg', '.png'))]
            if bgs:
                bg = cv2.imread(os.path.join(bg_dir, random.choice(bgs)))
                if bg is not None:
                    return cv2.resize(bg, (w, h))
        # 纯色/渐变背景
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        color = random.randint(80, 180)
        if random.random() < 0.5:
            bg[:] = (color, color, color)
        else:
            for y in range(h):
                c = int(color + (y/h) * random.randint(-40, 40))
                bg[y, :] = (max(0, min(255, c)),) * 3
        return bg

    split_idx = int(num_samples * 0.8)
    splits = [('train', split_idx), ('val', num_samples - split_idx)]

    for split_name, count in splits:
        split_img_dir = os.path.join(img_dir, split_name)
        split_label_dir = os.path.join(label_dir, split_name)
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_label_dir, exist_ok=True)

        for i in range(count):
            # 生成车牌
            plate, _, plate_text = create_single_plate(char_db)

            # 背景图
            bg_w, bg_h = 640, 480
            bg = make_background(bg_w, bg_h)

            # 随机放置车牌
            plate_h, plate_w = plate.shape[:2]
            scale = random.uniform(0.15, 0.4)
            new_w = int(bg_w * scale)
            new_h = int(plate_h * (new_w / plate_w))
            plate_resized = cv2.resize(plate, (new_w, new_h))

            max_x = bg_w - new_w
            max_y = bg_h - new_h
            x = random.randint(0, max_x) if max_x > 0 else 0
            y = random.randint(0, max_y) if max_y > 0 else 0

            # 贴到背景
            for c in range(3):
                roi = bg[y:y+new_h, x:x+new_w, c]
                # 简单混合
                plate_channel = plate_resized[:, :, c]
                mask = plate_channel < 200  # 蓝色背景区域用背景
                bg[y:y+new_h, x:x+new_w, c] = np.where(mask, roi, plate_channel)

            # YOLO标注: 车牌类别0
            cx = (x + new_w / 2) / bg_w
            cy = (y + new_h / 2) / bg_h
            nw = new_w / bg_w
            nh = new_h / bg_h

            fname = f"car_{i:06d}"
            Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)).save(os.path.join(split_img_dir, f"{fname}.jpg"), quality=90)

            with open(os.path.join(split_label_dir, f"{fname}.txt"), 'w') as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

            if (i+1) % 100 == 0:
                print(f"  [{split_name}] 已生成 {i+1}/{count} 张")

        print(f"[完成] {split_name}: {count} 张")

    # data.yaml
    with open(os.path.join(out_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(f"train: ./images/train\n")
        f.write(f"val: ./images/val\n")
        f.write(f"nc: 1\n")
        f.write(f"names: ['plate']\n")

    print(f"\n车牌检测数据已生成到: {out_dir}")
    return out_dir


# ============ YOLO分类数据（备选方案） ============

def prepare_classification_data(val_split=0.15):
    """整理YOLO-cls格式的字符分类数据集"""
    out_dir = os.path.join(OUTPUT_DIR, 'classification')
    train_dir = os.path.join(out_dir, 'train')
    val_dir = os.path.join(out_dir, 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 省份
    ch_dir = os.path.join(DATA_ROOT, 'chinese-characters')
    for label_idx, ch in enumerate(CHINESE_LIST):
        class_dir = os.path.join(ch_dir, str(label_idx))
        if not os.path.isdir(class_dir):
            continue
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        random.shuffle(files)
        split = int(len(files) * val_split)
        for fname in files[split:]:
            dst = os.path.join(train_dir, f"province_{label_idx}")
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, fname), os.path.join(dst, fname))
        for fname in files[:split]:
            dst = os.path.join(val_dir, f"province_{label_idx}")
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, fname), os.path.join(dst, fname))

    # 数字
    for d in range(10):
        class_dir = os.path.join(DATA_ROOT, str(d))
        if not os.path.isdir(class_dir):
            continue
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        random.shuffle(files)
        split = int(len(files) * val_split)
        for fname in files[split:]:
            dst = os.path.join(train_dir, str(d))
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, fname), os.path.join(dst, fname))
        for fname in files[:split]:
            dst = os.path.join(val_dir, str(d))
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, fname), os.path.join(dst, fname))

    # 字母
    letters_dir = os.path.join(DATA_ROOT, 'letters')
    for i in range(10, 36):
        class_dir = os.path.join(letters_dir, str(i))
        if not os.path.isdir(class_dir):
            continue
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        random.shuffle(files)
        split = int(len(files) * val_split)
        for fname in files[split:]:
            dst = os.path.join(train_dir, str(i))
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, fname), os.path.join(dst, fname))
        for fname in files[:split]:
            dst = os.path.join(val_dir, str(i))
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, fname), os.path.join(dst, fname))

    print(f"分类数据已整理到: {out_dir}")
    return out_dir


if __name__ == '__main__':
    print("=" * 50)
    print("加载字符图片...")
    char_db = load_char_images()

    print("\n" + "=" * 50)
    print("生成字符检测训练数据...")
    generate_char_detection_data(char_db, num_samples=2000)

    print("\n" + "=" * 50)
    print("生成车牌检测训练数据...")
    generate_plate_detection_data(char_db, num_samples=500)

    print("\n" + "=" * 50)
    print("所有数据生成完成!")
