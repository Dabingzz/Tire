import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def detect_tire_particles(image_path, show_results=True):
    """
    检测轮胎颗粒的主函数
    
    参数:
    image_path: 图像文件路径
    show_results: 是否显示结果图像
    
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
    
    # 图像预处理
    # 双边滤波，兼顾降噪和边缘保留
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 2. 二值化处理
    # 使用OTSU自动阈值或手动设置阈值
    # _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 手动设置阈值为50
    _, binary = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)

    # 3. 形态学操作
    # 定义结构元素
    kernel = np.ones((10, 10), np.uint8)
    
    # 开运算：先腐蚀后膨胀，去除小噪点
    closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # 4. 查找轮廓
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 分析轮廓并筛选颗粒
    particles = []
    min_area = 100  # 最小面积阈值，过滤掉太小的噪点
    max_area = float('inf')  # 最大面积阈值，过滤掉过大的区域
    
    for i, contour in enumerate(contours):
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
                cx, cy = x + w//2, y + h//2
            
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
            
            # 存储颗粒信息
            particle_info = {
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
            }
            particles.append(particle_info)
    
    # 准备结果数据
    particles_info = {
        'total_count': len(particles),
        'particles': particles,
        'original_image': img,
        'processed_image': closing,
        'gray_image': gray
    }
    
    # 显示结果
    if show_results:
        visualize_results(particles_info)
    
    return particles_info

def visualize_results(particles_info):
    """
    可视化检测结果
    """
    particles = particles_info['particles']
    original_img = particles_info['original_image']
    processed_img = particles_info['processed_image']
    
    # 创建结果图像
    result_img = original_img.copy()
    
    # 在原图上标记检测到的颗粒
    for particle in particles:
        # 绘制轮廓
        cv2.drawContours(result_img, [particle['contour']], -1, (0, 255, 0), 2)
        
        # 标记中心点
        center = (particle['center_x'], particle['center_y'])
        cv2.circle(result_img, center, 3, (255, 0, 0), -1)
        
        # 添加颗粒ID标签
        cv2.putText(result_img, str(particle['id']), 
            (particle['center_x'] + 5, (particle['center_y'] - 5) if particle['center_y'] >= 80 else 80),
            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)
    # 设置字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建显示窗口
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 原始图像
    axes[0, 0].imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')
    
    # 处理后的二值图像
    axes[0, 1].imshow(processed_img, cmap='gray')
    axes[0, 1].set_title('处理后的二值图像')
    axes[0, 1].axis('off')
    
    # 检测结果
    axes[1, 0].imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f'检测结果 (共{particles_info["total_count"]}个颗粒)')
    axes[1, 0].axis('off')
    
    # 颗粒尺寸分布直方图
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
    plt.show()

def export_results(particles_info, output_file='tire_particles_analysis.csv'):
    """
    导出检测结果到CSV文件
    """
    if not particles_info['particles']:
        print("没有检测到颗粒，无法导出结果")
        return
    
    # 创建DataFrame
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
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"检测结果已导出到: {output_file}")
    
    # 打印统计信息
    print(f"\n=== 检测统计 ===")
    print(f"总颗粒数: {len(particles_info['particles'])}")
    print(f"平均面积: {df['面积(像素)'].mean():.2f} 像素²")
    print(f"平均等效直径: {df['等效直径(像素)'].mean():.2f} 像素")
    print(f"面积范围: {df['面积(像素)'].min():.0f} - {df['面积(像素)'].max():.0f} 像素²")
    
    return df

def main():
    """
    主函数 - 使用示例
    """
    # 图像文件路径（请根据实际情况修改）
    image_path = r"./source/tire/20241213_3.png" # 替换为您的图像文件路径
    
    print("开始检测轮胎颗粒...")
    
    # 执行检测
    results = detect_tire_particles(image_path, show_results=True)
    
    if results:
        # 导出结果
        df = export_results(results)
        
        # 显示前几个检测结果
        if df is not None:
            print("\n所有检测到的颗粒:")
            print(df)
    else:
        print("检测失败，请检查图像文件路径")

if __name__ == "__main__":
    main()
