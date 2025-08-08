from itertools import count
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from skimage.feature import graycomatrix, graycoprops
from skimage.feature import local_binary_pattern

# 确保中文显示正常
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def detect_tire_particles(image_path, show_results=False):
    """
    检测单张轮胎颗粒图像的特征

    参数:
    image_path: 图像文件路径
    show_results: 是否显示结果图像（批量处理时默认关闭）

    返回:
    particles: 包含该图像中所有颗粒特征的列表
    """

    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"警告：无法读取图像 {image_path}，已跳过")
        return []

    # 转换为灰度图像
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 图像预处理
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)  # 双边滤波
    _, binary = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)  # 二值化

    # 形态学操作
    kernel = np.ones((10, 10), np.uint8)
    closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel, iterations=1)

    # 查找轮廓
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 分析轮廓并筛选颗粒
    particles = []
    min_area = 10  # 最小面积阈值
    max_area = float('inf')  # 最大面积阈值

    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)

        # 面积筛选
        if min_area < area < max_area:
            # 计算轮廓的外接矩形
            x, y, w, h = cv2.boundingRect(contour)

            # 计算轮廓的中心点
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + w // 2, y + h // 2

            # 计算轮廓的周长
            perimeter = cv2.arcLength(contour, True)

            # 计算圆形度 (4π*面积/周长²)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
            else:
                circularity = 0

            # 计算等效直径
            equivalent_diameter = np.sqrt(4 * area / np.pi)

            # 计算长宽比
            aspect_ratio = float(w) / h if h != 0 else 0

            # ---------------------- 形状细节特征 ----------------------
            # 1. 凸度（凸包面积与实际面积的比值）
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            convexity = float(area) / hull_area if hull_area > 0 else 0

            # 2. 凹点数
            defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
            concave_points = 0
            if defects is not None:
                concave_points = sum(1 for i in range(defects.shape[0]) if defects[i, 0, 3] > 10000)  # 过滤微小凹陷

            # 3. Hu矩（7个不变矩）
            moments = cv2.moments(contour)
            hu_moments = cv2.HuMoments(moments).flatten()
            # 对Hu矩取对数以增强区分度
            for i in range(7):
                if hu_moments[i] != 0:
                    hu_moments[i] = -np.sign(hu_moments[i]) * np.log10(np.abs(hu_moments[i]))

            # ---------------------- 边界与轮廓特征 ----------------------
            # 1. 最小外接矩形的旋转角度
            rect = cv2.minAreaRect(contour)
            rotation_angle = rect[2]  # 旋转角度

            # 2. 边界矩形与轮廓的重叠率
            bounding_rect_area = w * h
            overlap_ratio = float(area) / bounding_rect_area if bounding_rect_area > 0 else 0

            # ---------------------- 灰度与纹理特征 ----------------------
            # 1. 提取颗粒区域的灰度值
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, -1)  # 绘制填充的轮廓作为掩码
            particle_pixels = gray[mask == 255]  # 获取颗粒区域的像素值

            mean_gray = np.mean(particle_pixels) if len(particle_pixels) > 0 else 0
            std_gray = np.std(particle_pixels) if len(particle_pixels) > 0 else 0

            # 2. 灰度共生矩阵(GLCM)特征
            glcm_contrast = 0
            glcm_correlation = 0
            glcm_energy = 0
            glcm_entropy = 0

            if len(particle_pixels) > 0:
                # 提取ROI区域
                roi = gray[y:y + h, x:x + w]
                roi_mask = mask[y:y + h, x:x + w]

                # 确保ROI有效
                if roi.shape[0] > 0 and roi.shape[1] > 0:
                    # 归一化到0-15以减少计算量
                    roi_normalized = (roi / 16).astype(np.uint8)
                    # 计算GLCM矩阵 (距离1，角度0)
                    glcm = graycomatrix(roi_normalized, distances=[1], angles=[0],
                                        levels=16, symmetric=True, normed=True)
                    glcm_contrast = graycoprops(glcm, 'contrast')[0, 0]
                    glcm_correlation = graycoprops(glcm, 'correlation')[0, 0]
                    glcm_energy = graycoprops(glcm, 'energy')[0, 0]
                    glcm_entropy = -np.sum(glcm * np.log2(glcm + 1e-10))  # 熵需要手动计算

            # 3. 局部二值模式(LBP)特征
            lbp_mean = 0
            if len(particle_pixels) > 0 and roi.shape[0] > 0 and roi.shape[1] > 0:
                lbp = local_binary_pattern(roi, 8, 1, method='uniform')
                lbp_mean = np.mean(lbp[roi_mask == 255])

            # 存储颗粒信息（包含所有特征）
            particle_info = {
                'image_name': os.path.basename(image_path),  # 新增：记录来源图像名称
                'id': len(particles) + 1,  # 图像内的颗粒ID
                'global_id': None,  # 全局唯一ID（后续汇总时生成）
                'center_x': cx,
                'center_y': cy,
                'area': area,
                'perimeter': perimeter,
                'equivalent_diameter': equivalent_diameter,
                'width': w,
                'height': h,
                'aspect_ratio': aspect_ratio,
                'circularity': circularity,

                # 形状特征
                'convexity': convexity,
                'concave_points': concave_points,
                'Hu矩1': hu_moments[0],
                'Hu矩2': hu_moments[1],
                'Hu矩3': hu_moments[2],
                'Hu矩4': hu_moments[3],
                'Hu矩5': hu_moments[4],
                'Hu矩6': hu_moments[5],
                'Hu矩7': hu_moments[6],

                # 边界特征
                'rotation_angle': rotation_angle,
                'overlap_ratio': overlap_ratio,

                # 灰度与纹理特征
                'mean_gray': mean_gray,
                'std_gray': std_gray,
                'GLCM对比度': glcm_contrast,
                'GLCM相关性': glcm_correlation,
                'GLCM能量': glcm_energy,
                'GLCM熵': glcm_entropy,
                'LBP均值': lbp_mean
            }
            particles.append(particle_info)

    if show_results:
        visualize_results(img, closing, particles)

    return particles


def visualize_results(original_img, processed_img, particles):
    """可视化单张图像的检测结果"""
    result_img = original_img.copy()

    # 在原图上标记检测到的颗粒
    for particle in particles:
        # 绘制轮廓（这里需要重新计算轮廓，或在detect函数中保留contour）
        # 简化处理：用边界框代替轮廓显示
        x = particle['center_x'] - particle['width'] // 2
        y = particle['center_y'] - particle['height'] // 2
        w = particle['width']
        h = particle['height']
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 标记中心点
        center = (particle['center_x'], particle['center_y'])
        cv2.circle(result_img, center, 3, (255, 0, 0), -1)

        # 添加颗粒ID标签
        cv2.putText(result_img, str(particle['id']),
                    (center[0] + 5, center[1] - 5 if center[1] >= 20 else 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # 创建显示窗口
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 原始图像
    axes[0].imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title('原始图像')
    axes[0].axis('off')

    # 处理后的二值图像
    axes[1].imshow(processed_img, cmap='gray')
    axes[1].set_title('处理后的二值图像')
    axes[1].axis('off')

    # 检测结果
    axes[2].imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f'检测结果 (共{len(particles)}个颗粒)')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()


def batch_process_images(input_dir, output_file, show_individual_results=False):
    """
    批量处理输入目录中的图像并汇总结果

    参数:
    input_dir: 输入图像目录（./target/tire/）
    output_file: 汇总结果输出路径
    show_individual_results: 是否显示每张图像的检测结果
    """
    # 验证输入目录是否存在
    if not os.path.exists(input_dir):
        print(f"错误：输入目录 {input_dir} 不存在")
        return

    # 创建输出目录（如果不存在）
    output_dir = os.path.dirname(output_file)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"已创建输出目录：{output_dir}")

    # 遍历目录中所有符合"image_i"格式的文件（i为数字）
    all_particles = []
    global_id_counter = 1  # 全局唯一ID计数器

    # 获取所有符合条件的文件
    image_files = []
    for filename in os.listdir(input_dir):
        # 匹配"image_i"格式（不限制扩展名）
        if filename.startswith("image_"):
            suffix = filename[len("image_"):]
            if suffix.split('.')[0].isdigit():  # 确保数字部分有效
                image_path = os.path.join(input_dir, filename)
                if os.path.isfile(image_path):
                    image_files.append(image_path)

    # 按数字序号排序（确保image_1, image_2, ...顺序处理）
    def extract_number(path):
        filename = os.path.basename(path)
        num_part = filename[len("image_"):].split('.')[0]
        return int(num_part) if num_part.isdigit() else 0

    image_files.sort(key=extract_number)

    # 批量处理图像
    total_images = len(image_files)
    print(f"发现 {total_images} 个符合条件的图像文件，开始处理...")

    for i, image_path in enumerate(image_files, 1):
        print(f"处理图像 {i}/{total_images}：{os.path.basename(image_path)}")
        particles = detect_tire_particles(
            image_path,
            show_results=show_individual_results
        )

        # 为每个颗粒分配全局ID
        for particle in particles:
            particle['global_id'] = global_id_counter
            global_id_counter += 1

        all_particles.extend(particles)

    # 导出汇总结果
    if all_particles:
        df = pd.DataFrame(all_particles)
        # 调整列顺序（将关键信息放在前面）
        column_order = [
            'global_id', 'image_name', 'id', 'center_x', 'center_y',
            'area', 'perimeter', 'equivalent_diameter', 'width', 'height',
            'aspect_ratio', 'circularity', 'convexity', 'concave_points',
            'Hu矩1', 'Hu矩2', 'Hu矩3', 'Hu矩4', 'Hu矩5', 'Hu矩6', 'Hu矩7',
            'rotation_angle', 'overlap_ratio', 'mean_gray', 'std_gray',
            'GLCM对比度', 'GLCM相关性', 'GLCM能量', 'GLCM熵', 'LBP均值'
        ]
        df = df[column_order]
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n所有图像处理完成！共检测到 {len(all_particles)} 个颗粒")
        print(f"汇总结果已导出到：{output_file}")
        return df
    else:
        print("\n所有图像处理完成，但未检测到任何颗粒")
        return None


def main():
    """主函数：批量处理图像并汇总结果"""
    # 配置路径
    input_dir = "./target/tire/"  # 输入图像目录
    output_file = "./target/extracted_features/tire_particles_analysis.csv"  # 汇总输出路径

    # 检查依赖
    try:
        import skimage
    except ImportError:
        print("正在安装所需依赖库...")
        os.system("pip install scikit-image")

    # 执行批量处理
    batch_process_images(
        input_dir=input_dir,
        output_file=output_file,
        show_individual_results=False  # 批量处理时默认不显示单张图像结果
    )


if __name__ == "__main__":
    main()