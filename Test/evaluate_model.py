import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import yaml

def load_config(config_path='Train/8.Real_Final_bak/config.yaml'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def evaluate_model():
    """评估模型性能"""
    # 加载配置
    cfg = load_config()
    
    # 模型路径
    model_path = 'models/number_0_99/2025_07_17_20_29_57/best_model.h5'
    
    print("="*50)
    print("模型评估报告")
    print("="*50)
    
    # 加载模型
    print(f"正在加载模型: {model_path}")
    model = keras.models.load_model(model_path)
    print("模型加载成功！")
    
    # 显示模型基本信息
    print(f"\n模型基本信息:")
    print(f"输入形状: {model.input_shape}")
    print(f"输出类别数: {model.output_shape[1]}")
    print(f"总参数量: {model.count_params():,}")
    
    # 创建数据生成器
    input_size = cfg['input_size']
    
    # 预处理函数
    def preprocess_input(x):
        return tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # 测试集数据生成器（不使用数据增强）
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    
    test_generator = test_datagen.flow_from_directory(
        'data/processed_dataset_num/test',  # 直接使用正确的路径
        target_size=(input_size, input_size),
        batch_size=64,  # 使用较小的batch_size进行评估
        class_mode='categorical',
        shuffle=False  # 评估时不打乱顺序
    )
    
    print(f"\n数据集信息:")
    print(f"测试集样本数: {test_generator.samples}")
    print(f"类别数: {test_generator.num_classes}")
    print(f"批次大小: {test_generator.batch_size}")
    print(f"步数: {len(test_generator)}")
    
    # 评估模型
    print(f"\n正在评估模型...")
    results = model.evaluate(test_generator, verbose=1)
    
    print(f"\n评估结果:")
    for i, metric_name in enumerate(model.metrics_names):
        if metric_name == 'accuracy':
            print(f"测试集准确率: {results[i]:.4f} ({results[i]*100:.2f}%)")
        elif metric_name == 'loss':
            print(f"测试集损失: {results[i]:.4f}")
        else:
            print(f"{metric_name}: {results[i]:.4f}")
    
    # 获取详细预测结果
    print(f"\n正在生成预测结果...")
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes
    
    # 计算每个类别的准确率
    class_names = list(test_generator.class_indices.keys())
    class_names.sort(key=lambda x: test_generator.class_indices[x])  # 按索引排序
    
    print(f"\n各类别准确率:")
    print("-" * 60)
    print(f"{'类别':<10} {'样本数':<8} {'正确数':<8} {'准确率':<10}")
    print("-" * 60)
    
    total_correct = 0
    total_samples = 0
    
    for i, class_name in enumerate(class_names):
        class_mask = (true_classes == i)
        class_correct = np.sum(predicted_classes[class_mask] == i)
        class_total = np.sum(class_mask)
        class_accuracy = class_correct / class_total if class_total > 0 else 0
        
        print(f"{class_name:<10} {class_total:<8} {class_correct:<8} {class_accuracy:.4f}")
        
        total_correct += class_correct
        total_samples += class_total
    
    print("-" * 60)
    overall_accuracy = total_correct / total_samples
    print(f"{'总计':<10} {total_samples:<8} {total_correct:<8} {overall_accuracy:.4f}")
    
    # 找出表现最好和最差的类别
    class_accuracies = []
    for i, class_name in enumerate(class_names):
        class_mask = (true_classes == i)
        class_correct = np.sum(predicted_classes[class_mask] == i)
        class_total = np.sum(class_mask)
        class_accuracy = class_correct / class_total if class_total > 0 else 0
        class_accuracies.append((class_name, class_accuracy, class_total))
    
    # 排序找出最好和最差的类别
    class_accuracies.sort(key=lambda x: x[1])
    
    print(f"\n表现最差的5个类别:")
    for i in range(min(5, len(class_accuracies))):
        name, acc, total = class_accuracies[i]
        print(f"  {name}: {acc:.4f} ({total} 样本)")
    
    print(f"\n表现最好的5个类别:")
    for i in range(max(0, len(class_accuracies)-5), len(class_accuracies)):
        name, acc, total = class_accuracies[i]
        print(f"  {name}: {acc:.4f} ({total} 样本)")
    
    print("="*50)
    print("评估完成！")
    print("="*50)

if __name__ == '__main__':
    evaluate_model()
