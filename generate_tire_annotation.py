import os
import cv2
import numpy as np
import shutil


def process_images(source_root="./source/day1", target_root="./target/day1_annotation",
                   visualize=True, save_visualization=True):
    """
    遍历源目录下所有.jpg和.tif图片，识别多个轮胎颗粒
    生成YOLO格式标注文件和可视化结果，并保存到目标目录

    参数:
        source_root: 源图片根目录，默认为./source
        target_root: 结果保存根目录，默认为./target/day1_annotation
        visualize: 是否显示标注结果
        save_visualization: 是否保存可视化结果
    """
    # 创建目标目录（如果不存在）
    os.makedirs(target_root, exist_ok=True)

    # 定义轮胎颗粒的类别ID（唯一类别）
    class_id = 0
    # 统计处理的文件数量和检测到的颗粒总数
    processed_count = 0
    total_particles = 0

    # 遍历源目录及其子目录
    for dirpath, _, filenames in os.walk(source_root):
        for filename in filenames:
            # 检查文件是否为.jpg或.tif格式
            if not (filename.lower().endswith('.jpg') or filename.lower().endswith('.tif')):
                continue

            img_path = os.path.join(dirpath, filename)

            # 读取图像
            img = cv2.imread(img_path)
            if img is None:
                print(f"警告：无法读取图片 {img_path}，已跳过")
                continue

            # 获取图片尺寸
            h, w = img.shape[:2]

            # 转换为灰度图像
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 图像预处理 - 双边滤波，兼顾降噪和边缘保留
            blurred = cv2.bilateralFilter(gray, 9, 75, 75)

            # 二值化处理 - 手动设置阈值为50
            _, binary = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)

            # 形态学操作
            # 定义结构元素
            kernel = np.ones((10, 10), np.uint8)

            # 先闭运算再开运算，去除小噪点并连接断开的区域
            closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
            opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel, iterations=1)

            # 查找轮廓
            contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 分析轮廓并筛选颗粒
            particles = []
            min_area = 100  # 最小面积阈值，过滤掉太小的噪点
            max_area = float('inf')  # 最大面积阈值，过滤掉过大的区域

            for contour in contours:
                # 计算轮廓面积
                area = cv2.contourArea(contour)

                # 面积筛选
                if min_area < area < max_area:
                    # 计算轮廓的外接矩形
                    x, y, w_box, h_box = cv2.boundingRect(contour)
                    particles.append((x, y, w_box, h_box))

            # 创建目标目录结构（与源目录保持一致）
            relative_path = os.path.relpath(dirpath, source_root)
            target_dir = os.path.join(target_root, relative_path)
            os.makedirs(target_dir, exist_ok=True)

            # 复制原始图片到目标目录（可选）
            # target_img_path = os.path.join(target_dir, filename)
            # shutil.copy2(img_path, target_img_path)

            if particles:
                # 生成标注文件名（与图片同名，后缀改为txt）
                label_name = os.path.splitext(filename)[0] + '.txt'
                label_path = os.path.join(target_dir, label_name)

                # 写入标注信息
                with open(label_path, 'w') as f:
                    for x, y, w_box, h_box in particles:
                        # 转换为YOLO所需的归一化坐标
                        x_center = (x + w_box / 2) / w
                        y_center = (y + h_box / 2) / h
                        width = w_box / w
                        height = h_box / h

                        # 确保坐标在0-1范围内
                        x_center = max(0, min(1, x_center))
                        y_center = max(0, min(1, y_center))
                        width = max(0, min(1, width))
                        height = max(0, min(1, height))

                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

                # 创建可视化结果
                vis_img = img.copy()
                # 绘制所有检测到的边界框
                for i, (x, y, w_box, h_box) in enumerate(particles):
                    cv2.rectangle(vis_img, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                    # 添加类别和编号标签
                    cv2.putText(vis_img, f"Part {i + 1}", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 保存可视化结果
                if save_visualization:
                    vis_name = os.path.splitext(filename)[0] + '_annotated.jpg'
                    vis_path = os.path.join(target_dir, vis_name)
                    cv2.imwrite(vis_path, vis_img)

                processed_count += 1
                total_particles += len(particles)
                print(f"已处理：{img_path} -> 保存标注和可视化结果到 {target_dir}，检测到 {len(particles)} 个颗粒")


    # 关闭所有窗口
    cv2.destroyAllWindows()
    print(f"\n处理完成，共处理 {processed_count} 个文件，检测到 {total_particles} 个轮胎颗粒")
    print(f"所有结果已保存到：{os.path.abspath(target_root)}")


if __name__ == "__main__":
    # 处理图片并将结果保存到指定目录
    process_images(
        source_root="./source/day1",
        target_root="./target/day1_annotation",
        visualize=True,  # 显示标注结果
        save_visualization=True  # 保存可视化结果
    )
