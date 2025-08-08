from ultralytics import YOLO

# 加载已训练好的模型（使用之前保存的best.pt）
model = YOLO("./tire_detection/tire_particle_model/weights/best.pt")

# 增量训练：在原有模型基础上继续训练新数据
results = model.train(
    data="./tire_dataset/dataset.yaml",  # 包含新增数据的配置文件（或合并后的总数据集）
    epochs=20,                # 增量训练轮次可适当减少（如原训练100轮，新增50轮）
    imgsz=640,
    batch=16,
    device='cpu',             # 或GPU设备
    augment=True,
    patience=10,              # 早停机制，避免过拟合
    project='tire_detection',
    name='tire_particle_model_incremental',  # 新模型保存目录
    resume=False              # 设为False（从当前权重开始，而非中断的训练）
)