import cv2
import numpy as np
import os


def is_rectangular(contour, epsilon_factor=0.03):
    """判断轮廓是否为矩形，调整了精度参数以更好识别边缘"""
    # 计算轮廓周长
    perimeter = cv2.arcLength(contour, True)
    if perimeter < 10:  # 过滤过小的轮廓
        return False
    # 多边形逼近，epsilon_factor值越大，逼近越粗略
    approx = cv2.approxPolyDP(contour, epsilon_factor * perimeter, True)

    # 矩形有4个顶点，且面积大于0，并且是凸多边形
    return len(approx) == 4 and cv2.isContourConvex(approx) and cv2.contourArea(approx) > 10


def crop_white_edge_images(big_image_path, output_dir, min_size, threshold_value=100):
    """从大图中裁剪出带偏白边缘的小图（图片间为黑色间隙）"""
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 读取图像
    image = cv2.imread(big_image_path)
    if image is None:
        print(f"无法读取图像: {big_image_path}")
        return

    # 复制原图用于绘制轮廓（仅用于调试）
    debug_image = image.copy()

    # 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 轻度高斯模糊，保留边缘同时减少噪声
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # 手动阈值处理 - 针对偏白边缘和黑色间隙的情况
    # 偏白边缘会被识别为白色(255)，黑色间隙会被识别为黑色(0)
    _, thresh = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY)

    # 保存阈值处理后的图像用于调试
    thresh_path = os.path.join(output_dir, "threshold_debug.png")
    cv2.imwrite(thresh_path, thresh)
    print(f"已保存阈值处理图: {thresh_path}")

    # 形态学操作，增强轮廓
    kernel = np.ones((2, 2), np.uint8)
    # 先膨胀增强边缘连接
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    # 再腐蚀去除细节噪声
    thresh = cv2.erode(thresh, kernel, iterations=1)

    # 查找轮廓 - 只找外部轮廓，因为图片间是黑色间隙
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 存储矩形区域
    rect_regions = []

    # 遍历所有轮廓，筛选出矩形
    for contour in contours:
        if is_rectangular(contour):
            # 获取边界框
            x, y, w, h = cv2.boundingRect(contour)

            # 过滤掉太小的矩形
            if w >= min_size and h >= min_size:
                # 轻微调整边界框，避免裁剪到边缘
                x += 1
                y += 1
                w -= 2
                h -= 2
                rect_regions.append((x, y, w, h))
                # 在调试图像上绘制矩形
                cv2.rectangle(debug_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 保存调试图像（显示检测到的矩形）
    debug_path = os.path.join(output_dir, "debug_detection.png")
    cv2.imwrite(debug_path, debug_image)
    print(f"已保存检测结果图: {debug_path}")

    # 按位置排序（先按y坐标，再按x坐标）
    rect_regions.sort(key=lambda r: (r[1], r[0]))

    # 裁剪并保存每个矩形区域
    for i, (x, y, w, h) in enumerate(rect_regions, 1):
        # 裁剪小图
        small_image = image[y:y + h, x:x + w]

        # 保存裁剪的小图
        output_path = os.path.join(output_dir, f"image_{i}.png")
        cv2.imwrite(output_path, small_image)
        print(f"已保存: {output_path}")

    print(f"完成！共裁剪出 {len(rect_regions)} 张小图")


if __name__ == "__main__":
    # 输入大图路径
    big_image_path = "./source/tire/20241213_3.png"  # 替换为你的大图路径
    # 输出目录
    output_dir = "./target/tire/tire3"
    # 最小尺寸阈值（可根据实际情况调整）
    min_size = 10  # 像素
    # 手动阈值（针对偏白边缘，建议值在80-150之间调整）
    # 边缘越接近白色，阈值可以越高；边缘偏灰，阈值应调低
    threshold_value = 70  # 初始值，可根据效果调整

    # 调用函数进行裁剪
    crop_white_edge_images(big_image_path, output_dir, min_size, threshold_value)
