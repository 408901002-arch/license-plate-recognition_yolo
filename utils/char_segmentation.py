"""
字符分割模块
基于轮廓分析 + 投影法分割车牌字符
支持多种二值化方法以适配真实图像
"""
import cv2
import numpy as np


def correct_skew(plate_img):
    """纠正车牌倾斜"""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h > w:
        plate_img = cv2.rotate(plate_img, cv2.ROTATE_90_CLOCKWISE)
    return plate_img


def remove_border(plate_img):
    """去除车牌边框白边"""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    rows_with_content = np.where(np.sum(binary, axis=1) < w * 255 * 0.95)[0]
    if len(rows_with_content) > 0:
        y1, y2 = rows_with_content[0], rows_with_content[-1]
        plate_img = plate_img[y1:y2+1]
    return plate_img


def segment_characters(plate_img):
    """
    分割车牌字符 — 自动适配不同输入尺寸
    返回: (字符图像列表, 字符区域列表, 二值化图像)
    """
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img

    # 缩放到标准比例
    gray = cv2.resize(gray, (240, 80))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # 尝试多种二值化方案，选择字符数最接近7的结果
    candidates = []

    # 方案1: 标准OTSU
    _, binary_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    chars1, regions1 = _contour_segment_ex(gray, binary_otsu)
    if len(chars1) >= 4:
        candidates.append((len(chars1), chars1, regions1, binary_otsu))

    # 方案2: CLAHE增强 + OTSU
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(blurred)
    _, binary_clahe = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    chars2, regions2 = _contour_segment_ex(gray, binary_clahe)
    if len(chars2) >= 4:
        candidates.append((len(chars2), chars2, regions2, binary_clahe))

    # 方案3: 自适应阈值
    binary_adapt = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 15, 3)
    chars3, regions3 = _contour_segment_ex(gray, binary_adapt)
    if len(chars3) >= 4:
        candidates.append((len(chars3), chars3, regions3, binary_adapt))

    # 方案4: 逆OTSU (用于深色文字浅色背景的情况)
    _, binary_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    chars4, regions4 = _contour_segment_ex(gray, binary_inv, invert=True)
    if len(chars4) >= 4:
        candidates.append((len(chars4), chars4, regions4, binary_inv))

    # 方案5: CLAHE + 固定阈值 (尝试多个阈值，取最佳)
    for th in range(130, 181, 5):
        _, binary_fixed = cv2.threshold(enhanced, th, 255, cv2.THRESH_BINARY)
        chars5, regions5 = _contour_segment_ex(gray, binary_fixed)
        if len(chars5) >= 4:
            candidates.append((len(chars5), chars5, regions5, binary_fixed))
        if len(chars5) == 7:
            break  # 找到完美结果，提前结束

    # 选择最接近7个字符的方案 (优先7个，其次最多)
    if candidates:
        # 按距离7的绝对差排序，相同时取字符数多的
        candidates.sort(key=lambda c: (abs(c[0] - 7), -c[0]))
        _, chars, regions, best_binary = candidates[0]
    else:
        # 所有方案都失败，用原始投影法兜底
        chars, regions = _projection_segment(binary_otsu, gray)
        best_binary = binary_otsu

    return chars, regions, best_binary


def _contour_segment_ex(gray, binary, invert=False):
    """增强的轮廓分割 — 多级腐蚀尝试分离粘连字符"""
    h, w = binary.shape
    target_count = 7  # 标准车牌7字符

    # 如果invert=True，说明文字是黑色(0)，背景是白色(255)
    # 此时查找黑色文字的轮廓
    if invert:
        search_binary = cv2.bitwise_not(binary)
    else:
        search_binary = binary

    # 多级腐蚀尝试: 从轻微到强烈
    for erode_kw in range(0, 6):
        kernel_size = 1 + erode_kw  # 1, 2, 3, 4, 5, 6
        if kernel_size > 1:
            kernel = np.ones((1, kernel_size), np.uint8)
            work_img = cv2.erode(search_binary, kernel, iterations=1)
        else:
            work_img = search_binary.copy()

        contours, _ = cv2.findContours(work_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        char_contours = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            # 字符特征: 面积适中, 高度占图像一定比例, 宽高比符合字符
            if area > h * w * 0.001 and 15 < ch < 78 and 3 < cw < 55:
                if x > 5 and x + cw < w - 5:
                    char_contours.append((x, y, cw, ch))

        char_contours = sorted(char_contours, key=lambda r: r[0])
        n_chars = len(char_contours)

        # 5-8个字符是理想范围
        if 5 <= n_chars <= 8:
            break
        # 如果腐蚀到最强还没达到5个，用最后的结果
        # 如果超过8个，用更弱腐蚀重新试... 实际上超过8个不太可能

    # 如果字符数超过8个(噪声太多)，合并邻近字符
    if len(char_contours) > 8:
        merged = []
        for r in char_contours:
            if merged and r[0] - (merged[-1][0] + merged[-1][2]) < 4:
                px, py, pw, ph = merged[-1]
                new_x = px
                new_w = (r[0] + r[2]) - px
                new_y = min(py, r[1])
                new_h = max(py + ph, r[1] + r[3]) - new_y
                merged[-1] = (new_x, new_y, new_w, new_h)
            else:
                merged.append(r)
        char_contours = merged

    # 如果字符数超过7，取宽度最大的7个
    if len(char_contours) > 7:
        char_contours = sorted(char_contours, key=lambda r: -r[2])[:7]
        char_contours = sorted(char_contours, key=lambda r: r[0])

    # 最后按x排序
    char_contours = sorted(char_contours, key=lambda r: r[0])

    chars = []
    regions = []
    for x, y, cw, ch in char_contours:
        char_img = gray[y:y+ch, x:x+cw]
        char_img = cv2.resize(char_img.astype(np.uint8), (16, 28))
        chars.append(char_img)
        regions.append((x, y, cw, ch))

    return chars, regions


def _projection_segment(binary, gray):
    """基于垂直投影的分割方法（备用）"""
    h, w = binary.shape
    v_proj = np.sum(binary == 255, axis=0)

    # 平滑投影曲线
    kernel = np.ones(5) / 5
    v_proj_smooth = np.convolve(v_proj.astype(float), kernel, mode='same')

    in_char = False
    char_regions = []
    start = 0
    threshold = h * 0.15

    for i in range(w):
        if not in_char and v_proj_smooth[i] > threshold:
            in_char = True
            start = i
        elif in_char and v_proj_smooth[i] <= threshold:
            in_char = False
            if i - start > 3:
                char_regions.append((start, i))
    if in_char:
        char_regions.append((start, w - 1))

    char_regions = [r for r in char_regions if r[0] > 8 and r[1] < w - 8]

    # 合并距离很近的区间
    merged = []
    for r in char_regions:
        if merged and r[0] - merged[-1][1] < 5:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    char_regions = merged

    # 分裂过宽的区间
    split = []
    for s, e in char_regions:
        width = e - s
        if width > 26 and len(char_regions) < 7:
            region_proj = v_proj[s:e].astype(float)
            max_val = region_proj.max()
            min_val = region_proj.min()
            if max_val > 0 and min_val < max_val * 0.5:
                min_pos = s + np.argmin(region_proj)
                if min_pos - s > 6 and e - min_pos > 6:
                    split.append((s, min_pos))
                    split.append((min_pos, e))
                else:
                    split.append((s, e))
            else:
                split.append((s, e))
        else:
            split.append((s, e))
    char_regions = split

    char_regions = [r for r in char_regions if r[1] - r[0] > 8]

    if len(char_regions) > 7:
        char_regions = sorted(char_regions, key=lambda r: -(r[1] - r[0]))[:7]
        char_regions = sorted(char_regions, key=lambda r: r[0])
    if len(char_regions) < 4:
        return [], []

    chars = []
    regions = []
    for start, end in char_regions:
        char_img = gray[:, start:end]
        char_img = cv2.resize(char_img.astype(np.uint8), (16, 28))
        chars.append(char_img)
        regions.append((start, 0, end - start, h))

    return chars, regions


def refine_character(char_img):
    """优化单个字符图像, 居中到28x16"""
    h, w = char_img.shape
    cols = np.where(np.sum(char_img > 128, axis=0) > 0)[0]
    rows = np.where(np.sum(char_img > 128, axis=1) > 0)[0]

    if len(cols) == 0 or len(rows) == 0:
        return char_img

    margin = 2
    x1 = max(0, cols[0] - margin)
    x2 = min(w, cols[-1] + margin)
    y1 = max(0, rows[0] - margin)
    y2 = min(h, rows[-1] + margin)

    cropped = char_img[y1:y2, x1:x2]
    result = np.zeros((28, 16), dtype=np.uint8)
    ch, cw = cropped.shape
    x_offset = (16 - cw) // 2
    y_offset = (28 - ch) // 2
    if x_offset >= 0 and y_offset >= 0:
        result[y_offset:y_offset+ch, x_offset:x_offset+cw] = cropped
    else:
        result = cv2.resize(cropped, (16, 28))
    return result
