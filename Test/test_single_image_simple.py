import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from PIL import Image
import time
import sys

# 设置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'

# 默认路径
DEFAULT_MODEL_PATH = "models/number_0_99/2025_07_17_20_29_57/best_model.h5"
DEFAULT_IMAGE_PATH = "data/processed_dataset_num/train/90/90_0002_rot90.jpg"
DEFAULT_LABEL_PATH = "models/number_0_99/2025_07_17_20_29_57/labels.txt"
DEFAULT_INPUT_SIZE = 128

def load_model(model_path):
    """加载模型"""
    print(f"正在加载模型: {model_path}")
    try:
        model = keras.models.load_model(model_path)
        print("模型加载成功！")
        return model
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None

def load_labels(label_path):
    """加载标签文件"""
    try:
        with open(label_path, 'r', encoding='utf-8') as f:
            labels = {}
            lines = f.readlines()
            # 直接使用每行一个类别名的格式
            for i, line in enumerate(lines):
                class_name = line.strip()
                if class_name:  # 忽略空行
                    labels[i] = class_name
            print(f"加载了 {len(labels)} 个类别标签")
            return labels
    except Exception as e:
        print(f"标签文件加载失败: {e}")
        return None

def preprocess_image(image_path, input_size=128):
    """预处理图像"""
    try:
        # 读取图像
        img = Image.open(image_path).convert('RGB')
        
        # 调整大小
        img = img.resize((input_size, input_size))
        
        # 转换为numpy数组
        img_array = np.array(img)
        
        # 扩展维度以匹配模型输入
        img_array = np.expand_dims(img_array, axis=0)
        
        # 应用MobileNetV2的预处理
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        
        return img_array, img
    except Exception as e:
        print(f"图像预处理失败: {e}")
        return None, None

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='使用TensorFlow测试单张图片分类')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH, help='模型文件路径')
    parser.add_argument('--image', type=str, default=DEFAULT_IMAGE_PATH, help='图像文件路径')
    parser.add_argument('--labels', type=str, default=DEFAULT_LABEL_PATH, help='标签文件路径')
    parser.add_argument('--size', type=int, default=DEFAULT_INPUT_SIZE, help='输入图像大小')
    args = parser.parse_args()
    
    # 加载模型
    model = load_model(args.model)
    if model is None:
        return
    
    # 加载标签
    labels = load_labels(args.labels)
    if labels is None:
        return
    
    # 打印标签映射
    print("\n标签映射:")
    for idx, name in labels.items():
        print(f"  {idx}: {name}")
    
    # 预处理图像
    img_array, img = preprocess_image(args.image, args.size)
    if img_array is None:
        return
    
    # 进行预测
    print("\n正在进行预测...")
    start_time = time.time()
    predictions = model.predict(img_array, verbose=0)
    end_time = time.time()
    inference_time = (end_time - start_time) * 1000  # 转换为毫秒
    
    # 获取最高概率的类别
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class] * 100
    
    # 打印结果
    print(f"\n预测结果:")
    if predicted_class in labels:
        print(f"类别: {labels[predicted_class]}")
    else:
        print(f"类别: 未知 (索引: {predicted_class})")
    print(f"置信度: {confidence:.2f}%")
    print(f"推理时间: {inference_time:.2f}毫秒")
    
    # 获取所有类别的概率
    class_probabilities = []
    for i, prob in enumerate(predictions[0]):
        if i in labels:
            class_probabilities.append((labels[i], prob * 100))
    
    # 按概率降序排序
    class_probabilities.sort(key=lambda x: x[1], reverse=True)
    
    print("\n前5个预测类别:")
    for i, (class_name, prob) in enumerate(class_probabilities[:5]):
        print(f"{i+1}. {class_name}: {prob:.2f}%")
    
    # 可视化结果
    plt.figure(figsize=(12, 6))
    
    # 显示图像
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    if predicted_class in labels:
        plt.title(f"预测: {labels[predicted_class]} ({confidence:.2f}%)\n推理时间: {inference_time:.2f}毫秒")
    else:
        plt.title(f"预测: 未知 (索引: {predicted_class}) ({confidence:.2f}%)\n推理时间: {inference_time:.2f}毫秒")
    plt.axis('off')
    
    # 显示概率条形图
    plt.subplot(1, 2, 2)
    class_names = [class_name for class_name, _ in class_probabilities[:5]]
    class_probs = [prob for _, prob in class_probabilities[:5]]
    
    y_pos = np.arange(len(class_names))
    plt.barh(y_pos, class_probs, align='center')
    plt.yticks(y_pos, class_names)
    plt.xlabel('概率 (%)')
    plt.title('前5个预测类别')
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main() 