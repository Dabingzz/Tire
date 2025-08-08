from ultralytics import YOLO
import cv2

model = YOLO('./tire_detection/tire_particle_model_incremental/weights/best.pt')  # 加载最佳模型

# 预测并可视化
image_path = "./source/day1"  # 含轮胎颗粒的测试图（可含多个）
results = model.predict(
    source=image_path,
    conf=0.5,  # 置信度阈值（过滤低置信度预测，0.5~0.7较合适）
    save=True  # 保存带检测框的图片
)

# 输出预测结果
for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()  # 边界框坐标
        conf = box.conf[0].item()  # 置信度
        print(f"检测到轮胎颗粒：位置({x1:.1f},{y1:.1f})-({x2:.1f},{y2:.1f})，置信度：{conf:.2f}")