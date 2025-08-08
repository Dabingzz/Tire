from ultralytics import YOLO

# 加载预训练模型（推荐nano版本，训练快；需更高精度可换yolov8s/m/l/x）
model = YOLO('yolov8n.pt')

# 开始训练
results = model.train(
    data='./tire_dataset/dataset.yaml',  # 配置文件路径
    epochs=100,           # 训练轮次（根据数据集大小调整，100~300）
    imgsz=640,            # 输入图片尺寸（统一缩放为640x640）
    batch=16,             # 批次大小（根据GPU显存调整，8~32）
    device=-1,             # 使用GPU训练（0为GPU编号，-1为CPU）
    workers=4,            # 数据加载线程数
    lr0=0.01,             # 初始学习率（默认即可）
    augment=True,         # 开启数据增强（关键：提升泛化能力）
    patience=20,          # 早停机制（20轮无提升则停止）
    project='tire_detection',  # 训练结果保存目录
    name='tire_particle_model' # 模型名称
)

# 验证模型（输出mAP等指标）
metrics = model.val()
print(f"验证集mAP@0.5: {metrics.box.map50:.3f}")  # 关键指标，越高越好