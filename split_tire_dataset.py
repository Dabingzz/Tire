import os
import shutil
import random
import re


def split_tire_dataset(train_ratio=0.7, seed=42):
    """
    将./target/tire/tire1目录下的image_i.png和对应的image_i.txt文件
    按比例划分为训练集和验证集，存储到./tire_dataset目录

    参数:
    train_ratio: 训练集占比，默认0.7
    seed: 随机种子，保证划分结果可复现
    """
    # 设置随机种子，确保划分结果可重复
    random.seed(seed)

    # 源目录和目标目录设置
    source_dir = "./target/tire/tire1"
    target_dir = "./tire_dataset"

    # 创建目标目录结构
    dirs = [
        f"{target_dir}/images/train",
        f"{target_dir}/images/val",
        f"{target_dir}/labels/train",
        f"{target_dir}/labels/val"
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

    # 匹配文件名格式：image_i.png（i为数字）
    img_pattern = re.compile(r'^image_(\d+)\.png$')

    # 收集所有符合条件的图片文件
    image_files = []
    for filename in os.listdir(source_dir):
        match = img_pattern.match(filename)
        if match:
            # 检查对应的标注文件是否存在
            base_name = f"image_{match.group(1)}"
            label_file = f"{base_name}.txt"
            if os.path.exists(os.path.join(source_dir, label_file)):
                image_files.append(base_name)
            else:
                print(f"警告：{filename} 缺少对应的标注文件 {label_file}，已跳过")

    if not image_files:
        print("错误：未找到符合条件的图片和标注文件")
        return

    # 打乱文件列表并按比例划分
    random.shuffle(image_files)
    train_size = int(len(image_files) * train_ratio)
    train_files = image_files[:train_size]
    val_files = image_files[train_size:]

    # 复制训练集文件
    for base_name in train_files:
        # 复制图片
        img_src = os.path.join(source_dir, f"{base_name}.png")
        img_dst = os.path.join(target_dir, f"images/train/{base_name}.png")
        shutil.copy(img_src, img_dst)

        # 复制标注
        label_src = os.path.join(source_dir, f"{base_name}.txt")
        label_dst = os.path.join(target_dir, f"labels/train/{base_name}.txt")
        shutil.copy(label_src, label_dst)

    # 复制验证集文件
    for base_name in val_files:
        # 复制图片
        img_src = os.path.join(source_dir, f"{base_name}.png")
        img_dst = os.path.join(target_dir, f"images/val/{base_name}.png")
        shutil.copy(img_src, img_dst)

        # 复制标注
        label_src = os.path.join(source_dir, f"{base_name}.txt")
        label_dst = os.path.join(target_dir, f"labels/val/{base_name}.txt")
        shutil.copy(label_src, label_dst)

    # 生成数据集配置文件
    config_content = f"""# 轮胎颗粒数据集配置文件
path: {os.path.abspath(target_dir)}  # 数据集根目录
train: images/train  # 训练集图片路径
val: images/val      # 验证集图片路径

nc: 1  # 类别数量
names: ['tire_particle']  # 类别名称
"""
    config_path = os.path.join(target_dir, "dataset.yaml")
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(config_content)

    # 输出划分结果
    print(f"数据集划分完成：")
    print(f"总样本数：{len(image_files)}")
    print(f"训练集：{len(train_files)} 个样本")
    print(f"验证集：{len(val_files)} 个样本")
    print(f"数据集配置文件已生成：{config_path}")


if __name__ == "__main__":
    # 可调整训练集比例，默认7:3划分
    split_tire_dataset(train_ratio=0.7)
