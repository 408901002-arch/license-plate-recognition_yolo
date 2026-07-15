"""
车牌识别 - YOLO实装版
流水线: YOLO检测车牌(primary) + 传统CV检测(fallback) → 字符分割 → CNN识别每个字符

使用的训练好的模型:
  - models/plate_model.pt              (YOLOv8, 车牌检测)
  - models/cnn_models/province_model.pth  (省份汉字, 8类)
  - models/cnn_models/alphanum_model.pth  (字母数字, 36类)

检测策略:
  1. 优先 YOLO 检测车牌 (置信度 >= threshold)
  2. YOLO 未检出 → 自动降级为传统CV颜色+边缘检测

不依赖 hyperlpr3
"""
import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from utils.char_segmentation import segment_characters, refine_character
from utils.model import CharCNN

# 可选: 传统CV检测降级
try:
    from utils.plate_detection import detect_plate as cv_detect_plate
    HAS_CV_FALLBACK = True
except ImportError:
    HAS_CV_FALLBACK = False

# 可选: YOLO
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

# ========== 类别映射 ==========
CHINESE_MAP = {
    0: '京', 1: '津', 2: '沪', 3: '渝',
    4: '苏', 5: '浙', 6: '皖', 7: '闽'
}

def _build_alphanum_map():
    m = {}
    for i in range(10):
        m[i] = str(i)
    for i in range(10, 36):
        m[i] = chr(ord('A') + (i - 10))
    return m

ALPHANUM_MAP = _build_alphanum_map()


# ========== CNN 模型加载 ==========
def load_model(model_path, num_classes, device='cpu'):
    model = CharCNN(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict_char(model, char_img, device='cpu'):
    img = char_img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(tensor).argmax(1).item()


# ========== 图片读取 ==========
def imread_chinese(path):
    pil_img = Image.open(path).convert('RGB')
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ========== YOLO 车牌检测 ==========
def detect_plate_yolo(yolo_model, img, conf_threshold=0.25):
    """
    YOLO 检测车牌区域
    返回 (plate_crop, bbox_xyxy, confidence) 或 (None, None, 0)
    """
    results = yolo_model(img, verbose=False)
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            best_idx = boxes.conf.argmax().item()
            conf = boxes.conf[best_idx].item()
            if conf < conf_threshold:
                return None, None, conf
            x1, y1, x2, y2 = map(int, boxes.xyxy[best_idx].tolist())
            h, w = img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return None, None, conf
            return img[y1:y2, x1:x2], (x1, y1, x2, y2), conf
    return None, None, 0.0


# ========== 字符识别 ==========
def recognize_chars(plate_img, province_model, alphanum_model, device='cpu'):
    """车牌图像 → 分割字符 → CNN识别，返回车牌文字"""
    chars, regions, binary = segment_characters(plate_img)
    if len(chars) == 0:
        return None

    result_chars = []
    for i, char_img in enumerate(chars[:7]):
        refined = refine_character(char_img)
        if i == 0:
            cls_id = predict_char(province_model, refined, device)
            char = CHINESE_MAP.get(cls_id, '?')
        else:
            cls_id = predict_char(alphanum_model, refined, device)
            char = ALPHANUM_MAP.get(cls_id, '?')
        result_chars.append(char)

    return ''.join(result_chars)


# ========== 主流程 ==========
def main():
    import argparse
    parser = argparse.ArgumentParser(description='车牌识别 - YOLO实装版')
    parser.add_argument('image_path', nargs='?', help='待识别图片路径')
    parser.add_argument('--yolo-conf', type=float, default=0.25,
                        help='YOLO置信度阈值 (默认0.25)')
    parser.add_argument('--draw', action='store_true',
                        help='显示检测结果图像')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    conf_threshold = args.yolo_conf

    # ---------- 加载 YOLO ----------
    yolo_model = None
    if HAS_YOLO:
        yolo_path = os.path.join(PROJECT_DIR, 'models', 'plate_model.pt')
        if os.path.exists(yolo_path):
            print("加载 YOLO 车牌检测模型...")
            yolo_model = YOLO(yolo_path)
            print("YOLO 模型加载完成")
        else:
            print(f"YOLO 模型不存在: {yolo_path}")
    else:
        print("提示: 未安装 ultralytics, 请运行: pip install ultralytics")
        if not HAS_CV_FALLBACK:
            print("错误: 无可用检测方式, 退出")
            sys.exit(1)

    # ---------- 加载 CNN ----------
    cnn_dir = os.path.join(PROJECT_DIR, 'models', 'cnn_models')
    print("加载 CNN 字符识别模型...")
    province_model = load_model(os.path.join(cnn_dir, 'province_model.pth'), 8, device)
    alphanum_model = load_model(os.path.join(cnn_dir, 'alphanum_model.pth'), 36, device)
    print("CNN 模型加载完成")

    # ---------- 获取图片路径 ----------
    if args.image_path:
        paths = [args.image_path]
    else:
        paths = []
        while True:
            path = input("\n输入图片路径 (输入 q 退出): ").strip()
            if path.lower() == 'q':
                break
            if os.path.exists(path):
                paths.append(path)
            else:
                print(f"文件不存在: {path}")

    # ---------- 处理每张图片 ----------
    for path in paths:
        if not os.path.exists(path):
            continue

        print(f"\n处理图片: {os.path.basename(path)}")
        img = imread_chinese(path)

        plate_img = None
        method = ""

        # 策略1: YOLO 检测
        if yolo_model is not None:
            plate_img, bbox, conf = detect_plate_yolo(yolo_model, img, conf_threshold)
            if plate_img is not None:
                method = f"YOLO (conf={conf:.2f})"
                if args.draw:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, f"YOLO {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 策略2: 降级为传统CV
        if plate_img is None and HAS_CV_FALLBACK:
            print("  YOLO 未检出 → 降级为传统CV检测...")
            plate_img, plate_rect = cv_detect_plate(path)
            if plate_img is not None:
                method = "CV Fallback"
                if args.draw and plate_rect:
                    x, y, w, h = plate_rect
                    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.putText(img, "CV", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        if plate_img is None:
            print("  结果: 未检测到车牌")
            continue

        print(f"  检测: {method}")

        plate_text = recognize_chars(plate_img, province_model, alphanum_model, device)
        if plate_text:
            print(f"  车牌: {plate_text}")
        else:
            print("  结果: 字符分割失败")

        if args.draw and plate_text:
            cv2.putText(img, plate_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imshow("Result", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
