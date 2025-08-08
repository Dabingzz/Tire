import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg  # 用于非交互式保存图片

# 创建目标目录（如果不存在）
os.makedirs("./target", exist_ok=True)


def detect_tire_particles(image_path, show_results=False):
    """
    检测轮胎颗粒的主函数

    参数:
    image_path: 图像文件路径
    show_results: 是否显示结果图像（批量处理时建议设为False）

    返回:
    particles_info: 包含检测到的颗粒信息的字典
    """

    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图像: {image_path}")
        return None

    # 转换为灰度图像
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 图像预处理 - 使用中值滤波（保留边缘+去噪）
    blurred = cv2.medianBlur(gray, 5)  # 5x5中值滤波核

    # 二值化处理（手动阈值，可根据实际情况调整）
    _, binary = cv2.threshold(blurred, 90, 255, cv2.THRESH_BINARY_INV)

    # 形态学操作
    kernel = np.ones((10, 10), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)  # 去噪点
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=1)  # 填充空洞



    # 查找轮廓
    contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 分析轮廓并筛选颗粒
    particles = []
    min_area = 100  # 最小面积阈值，可调整
    max_area = float('inf')

    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(contour)

            # 计算中心点
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + w // 2, y + h // 2

            # 计算其他参数
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            equivalent_diameter = np.sqrt(4 * area / np.pi)
            aspect_ratio = float(w) / h if h != 0 else 0

            particles.append({
                'id': len(particles) + 1,
                'center_x': cx,
                'center_y': cy,
                'area': area,
                'perimeter': perimeter,
                'equivalent_diameter': equivalent_diameter,
                'width': w,
                'height': h,
                'aspect_ratio': aspect_ratio,
                'circularity': circularity,
                'contour': contour
            })

    # 准备结果数据
    particles_info = {
        'total_count': len(particles),
        'particles': particles,
        'original_image': img,
        'processed_image': closing,
        'gray_image': gray,
        'binary_image': binary,  # 新增二值图保存
        'image_name': os.path.basename(image_path)  # 记录文件名
    }

    if show_results:
        visualize_results(particles_info)

    return particles_info


def visualize_results(particles_info, save_path=None):
    """
    可视化检测结果并可选保存
    """
    particles = particles_info['particles']
    original_img = particles_info['original_image']
    processed_img = particles_info['processed_image']
    binary_img = particles_info['binary_image']
    image_name = particles_info['image_name']

    # 绘制结果图（标记颗粒）
    result_img = original_img.copy()
    for particle in particles:
        cv2.drawContours(result_img, [particle['contour']], -1, (0, 255, 0), 2)
        center = (particle['center_x'], particle['center_y'])
        cv2.circle(result_img, center, 3, (255, 0, 0), -1)
        cv2.putText(result_img, str(particle['id']),
                    (center[0] + 5, center[1] - 5 if center[1] >= 80 else 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)

    # 设置中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建显示窗口
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 原始图像
    axes[0, 0].imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')

    # 二值图像
    axes[0, 1].imshow(binary_img, cmap='gray')
    axes[0, 1].set_title('二值化图像')
    axes[0, 1].axis('off')

    # 检测结果
    axes[1, 0].imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f'检测结果 (共{particles_info["total_count"]}个颗粒)')
    axes[1, 0].axis('off')

    # 颗粒尺寸分布
    if particles:
        diameters = [p['equivalent_diameter'] for p in particles]
        axes[1, 1].hist(diameters, bins=15, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('颗粒等效直径分布')
        axes[1, 1].set_xlabel('等效直径 (像素)')
        axes[1, 1].set_ylabel('频数')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, '未检测到颗粒', ha='center', va='center')
        axes[1, 1].set_title('颗粒尺寸分布')

    plt.tight_layout()

    # 保存图片（如果指定了路径）
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"结果图已保存至: {save_path}")

    # 不显示（批量处理时关闭）
    plt.close(fig)


def export_results(particles_info, output_dir="./target"):
    """
    导出颗粒信息到CSV（按图像分组）
    """
    if not particles_info['particles']:
        print(f"图像 {particles_info['image_name']} 未检测到颗粒，跳过CSV导出")
        return

    # 生成CSV文件名（与图像名对应）
    base_name = os.path.splitext(particles_info['image_name'])[0]
    csv_path = os.path.join(output_dir, f"{base_name}_analysis.csv")

    # 转换为DataFrame
    data = []
    for particle in particles_info['particles']:
        data.append({
            'ID': particle['id'],
            '中心X': particle['center_x'],
            '中心Y': particle['center_y'],
            '面积(像素)': particle['area'],
            '周长(像素)': particle['perimeter'],
            '等效直径(像素)': round(particle['equivalent_diameter'], 2),
            '宽度(像素)': particle['width'],
            '高度(像素)': particle['height'],
            '长宽比': round(particle['aspect_ratio'], 3),
            '圆形度': round(particle['circularity'], 3)
        })

    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"颗粒分析CSV已保存至: {csv_path}")
    return df


def process_all_images(source_dir="./source", target_dir="./target"):
    """
    批量处理source_dir下的所有图片
    """
    # 获取所有图片文件（支持常见格式）
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    image_files = [
        f for f in os.listdir(source_dir)
        if f.lower().endswith(image_extensions)
    ]

    if not image_files:
        print(f"在 {source_dir} 目录下未找到图片文件")
        return

    # 逐个处理图片
    for i, img_file in enumerate(image_files, 1):
        img_path = os.path.join(source_dir, img_file)
        print(f"\n===== 处理第 {i}/{len(image_files)} 张图片: {img_file} =====")

        # 检测颗粒
        results = detect_tire_particles(img_path, show_results=False)
        if not results:
            continue

        # 保存结果图片（与原图同名，加后缀）
        base_name = os.path.splitext(img_file)[0]
        result_img_path = os.path.join(target_dir, f"{base_name}_result.png")
        visualize_results(results, save_path=result_img_path)

        # 导出CSV分析结果
        export_results(results, output_dir=target_dir)


if __name__ == "__main__":
    # 批量处理所有图片
    process_all_images()
    print("\n所有图片处理完成！结果已保存至 ./target 目录")