"""
图像预处理工具
包含Gamma变换、高斯平滑、Sobel边缘检测、形态学操作等
参考Word文档第(二)节: 图片预处理
"""
import cv2
import numpy as np


def gamma_transform(img, gamma=1.5):
    """Gamma变换，提高图像暗部信息"""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)], dtype=np.uint8)
    return cv2.LUT(img, table)


def gaussian_blur(img, kernel_size=(5, 5), sigma=1):
    """高斯平滑去噪"""
    return cv2.GaussianBlur(img, kernel_size, sigma)


def to_grayscale(img):
    """转灰度图"""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def sobel_edge_detection(gray_img):
    """Sobel边缘检测，返回水平+垂直边缘融合结果"""
    sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobel_x, sobel_y)
    sobel = np.uint8(np.clip(sobel, 0, 255))
    return sobel


def binarize(img, thresh=127, method=cv2.THRESH_BINARY):
    """二值化"""
    _, binary = cv2.threshold(img, thresh, 255, method)
    return binary


def morphological_operations(binary_img):
    """形态学操作: 顶帽运算 + 膨胀 + 腐蚀"""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    # 顶帽运算
    tophat = cv2.morphologyEx(binary_img, cv2.MORPH_TOPHAT, kernel)
    # 膨胀
    dilated = cv2.dilate(tophat, kernel, iterations=2)
    # 腐蚀
    eroded = cv2.erode(dilated, kernel, iterations=1)
    return eroded


def preprocess_pipeline(img, gamma=1.5):
    """完整预处理流程"""
    # 1. Gamma变换
    gamma_img = gamma_transform(img, gamma)
    # 2. 高斯平滑
    blurred = gaussian_blur(gamma_img)
    # 3. 转灰度
    gray = to_grayscale(blurred)
    # 4. Sobel边缘检测
    sobel = sobel_edge_detection(gray)
    # 5. 二值化
    binary = binarize(sobel, thresh=100)
    # 6. 形态学操作
    morph = morphological_operations(binary)
    return morph, gray
