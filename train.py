"""
训练YOLOv8模型
1. 车牌检测模型
2. 字符检测+分类模型
"""
import os
import sys
from ultralytics import YOLO

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

EPOCHS_PLATE = 20
EPOCHS_CHAR = 30
PATIENCE = 10  # early stopping


def train_plate_detection():
    """训练车牌检测模型"""
    print("=" * 60)
    print("训练车牌检测模型")
    print("=" * 60)

    data_yaml = os.path.join(DATA_DIR, 'plate_detection', 'data.yaml')
    if not os.path.exists(data_yaml):
        print(f"错误: 找不到 {data_yaml}")
        return None

    model = YOLO('yolov8n.pt')

    results = model.train(
        data=data_yaml,
        epochs=EPOCHS_PLATE,
        imgsz=320,
        batch=8,
        patience=PATIENCE,
        device='cpu',
        project=os.path.join(MODEL_DIR, 'plate_detection'),
        name='exp',
        exist_ok=True,
        verbose=True,
        lr0=0.01,
        augment=True,
        workers=0,
        amp=True,
    )

    # 保存最佳模型
    best_path = os.path.join(MODEL_DIR, 'plate_detection', 'exp', 'weights', 'best.pt')
    final_path = os.path.join(MODEL_DIR, 'plate_model.pt')
    if os.path.exists(best_path):
        os.rename(best_path, final_path)
        print(f"车牌检测模型已保存: {final_path}")
        return final_path
    return None


def train_char_detection():
    """训练字符检测模型"""
    print("=" * 60)
    print("训练字符检测+分类模型")
    print("=" * 60)

    data_yaml = os.path.join(DATA_DIR, 'char_detection', 'data.yaml')
    if not os.path.exists(data_yaml):
        print(f"错误: 找不到 {data_yaml}")
        return None

    model = YOLO('yolov8n.pt')

    results = model.train(
        data=data_yaml,
        epochs=EPOCHS_CHAR,
        imgsz=320,
        batch=32,
        patience=PATIENCE,
        device=0,
        project=os.path.join(MODEL_DIR, 'char_detection'),
        name='exp',
        exist_ok=True,
        verbose=True,
        lr0=0.01,
        augment=True,
        amp=True,
    )

    best_path = os.path.join(MODEL_DIR, 'char_detection', 'exp', 'weights', 'best.pt')
    final_path = os.path.join(MODEL_DIR, 'char_model.pt')
    if os.path.exists(best_path):
        os.rename(best_path, final_path)
        print(f"字符检测模型已保存: {final_path}")
        return final_path
    return None


if __name__ == '__main__':
    print(f"设备: CPU")
    print(f"车牌检测: {EPOCHS_PLATE} epochs | 字符检测: {EPOCHS_CHAR} epochs")

    # 先训练车牌检测（数据量小，速度快）
    plate_model = train_plate_detection()
    if plate_model:
        print(f"\n车牌检测模型训练完成!")

    # 再训练字符检测
    char_model = train_char_detection()
    if char_model:
        print(f"\n字符检测模型训练完成!")

    print("\n所有模型训练完成!")
