"""
车牌检测模块
通过边缘检测+轮廓查找定位车牌区域
参考Word文档第(二)(三)节
"""
import cv2
import numpy as np
from .preprocess import preprocess_pipeline


def find_plate_contour(morph_img, original_img):
    """在形态学处理后的图像中查找车牌轮廓"""
    contours, _ = cv2.findContours(morph_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    h, w = original_img.shape[:2]
    plate_candidates = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        aspect_ratio = cw / max(ch, 1)

        # 车牌宽高比约 2.5~5.5，面积适中 (不超过图像50%)
        if w * h * 0.01 < area < w * h * 0.5 and 2.0 < aspect_ratio < 6.0:
            plate_candidates.append((x, y, cw, ch))

    return plate_candidates


def _plate_score(rect, img_h):
    """综合评分: 面积 × 宽高比接近标准车牌(3.14) × 位置偏下(车牌通常在车底)"""
    _, y, cw, ch, area = rect
    aspect = cw / max(ch, 1)
    # 宽高比越接近3.14得分越高
    penalty = min(abs(aspect - 3.14) / 3.0, 1.0)
    aspect_score = 1.0 - penalty * 0.4
    # 位置偏下加分 (车牌通常在下半部分)
    y_center = y + ch / 2
    pos_score = (y_center / img_h) ** 2
    return area * aspect_score * pos_score


def detect_plate(image_path):
    """
    检测车牌位置
    返回: (plate_img, (x, y, w, h)) 或 (None, None)
    """
    img = cv2.imread(image_path)
    if img is None:
        from PIL import Image
        pil_img = Image.open(image_path)
        if pil_img.mode == 'RGBA':
            pil_img = pil_img.convert('RGB')
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    original = img.copy()
    h_i, w_i = img.shape[:2]

    # 方法1: 蓝色车牌颜色检测
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (100, 80, 80), (130, 255, 255))
    kernel = np.ones((5, 5), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blue_contours = sorted(blue_contours, key=cv2.contourArea, reverse=True)

    candidates = []
    for cnt in blue_contours[:10]:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect = cw / max(ch, 1)
        if area > w_i * h_i * 0.002 and 2.0 < aspect < 6.0:
            candidates.append((x, y, cw, ch, area))

    # 方法2: 边缘检测+轮廓法（仅当颜色检测未找到候选时）
    if not candidates:
        morph, gray = preprocess_pipeline(img)
        edge_candidates = find_plate_contour(morph, original)
        for x, y, cw, ch in edge_candidates:
            candidates.append((x, y, cw, ch, cw * ch))

    if not candidates:
        return None, None

    x, y, cw, ch, _ = max(candidates, key=lambda r: _plate_score(r, h_i))
    margin_x = int(cw * 0.08)
    margin_y = int(ch * 0.15)
    x = max(0, x - margin_x)
    y = max(0, y - margin_y)
    cw = min(original.shape[1] - x, cw + 2 * margin_x)
    ch = min(original.shape[0] - y, ch + 2 * margin_y)

    plate_img = original[y:y+ch, x:x+cw]
    return plate_img, (x, y, cw, ch)
