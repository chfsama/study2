# batch_evaluate.py
from pathlib import Path
from predict import BrainTumorPredictor
from sklearn.metrics import accuracy_score, classification_report

# 加载模型
predictor = BrainTumorPredictor(
    model_path='./checkpoints/best_model.pth',
    model_name='efficientnet_b0'
)

# 定义真实标签映射
class_mapping = {
    'glioma': 'glioma',
    'meningioma': 'meningioma',
    'pituitary': 'pituitary',
    'no_tumor': 'no_tumor'
}

# 测试所有类别
test_dir = Path('./classification_task/test')
all_predictions = []
all_labels = []

print("开始批量预测...")
for class_name in class_mapping.keys():
    class_dir = test_dir / class_name
    image_paths = list(class_dir.glob('*.jpg'))
    
    print(f"\n处理 {class_name} 类别 ({len(image_paths)} 张图片)...")
    
    for img_path in image_paths:
        result = predictor.predict(img_path)
        all_predictions.append(result['predicted_class'])
        all_labels.append(class_name)

# 计算准确率
accuracy = accuracy_score(all_labels, all_predictions)
print(f"\n{'='*60}")
print(f"总体准确率: {accuracy:.4f}")
print(f"\n详细分类报告:")
print(classification_report(all_labels, all_predictions, digits=4))