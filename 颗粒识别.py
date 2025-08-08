import cv2
import numpy as np

img = cv2.imread("./source/002.tif")

# 1. 预处理：增强边缘 + 平衡去噪
# 转换为灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 双边滤波：去噪同时保留边缘（比单纯中值滤波更适合边缘不连续场景）
gray = cv2.bilateralFilter(gray, 9, 60, 60)
# 轻微锐化增强边缘对比度（帮助后续阈值化保留边缘）
kernel_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
gray = cv2.filter2D(gray, -1, kernel_sharpen)

dst = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    81,
    5)

# 椭圆结构元素更贴合颗粒形态，增强轮廓连续性
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
# 第一轮：小核闭运算连接细小缺口
dst = cv2.morphologyEx(dst, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
# # 第二轮：大核闭运算连接较大缺口
# dst = cv2.morphologyEx(dst, cv2.MORPH_CLOSE, kernel, iterations=2)
# 轻度开运算去除闭运算引入的小噪声
dst = cv2.morphologyEx(dst, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

contours, hierarchy = cv2.findContours(dst, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

cv2.drawContours(dst, contours, -1, (120, 0, 0), 1)

count = 0
area_avrg = 0
for i, cnt in enumerate(contours):
    area = cv2.contourArea(cnt)
    if area < 50 or area > 2000000:
        continue

    if hierarchy[0][i][3] != -1:
        continue

    perimeter = cv2.arcLength(cnt, closed=True)
    if perimeter == 0:
        continue
    length_area_ratio = perimeter / area
    if length_area_ratio > 0.8:  # 比值越小，轮廓越紧凑（可根据物体形状调整）
        continue

    count += 1
    area_avrg += area

    rect = cv2.boundingRect(cnt)
    print("x:{} Y:{} area:{}".format(rect[0], rect[1],area))

    cv2.rectangle(img,rect,(0,0,255),2)

    y = 10 if rect[1]<10 else rect[1]
    cv2.putText(img, str(count), (rect[0],y), cv2.FONT_HERSHEY_COMPLEX, 4, (0, 255, 0), 2)

# print('个数',count,' 平均面积',area_avrg/count)

cv2.namedWindow("image", 2)
cv2.imshow("image", img)

cv2.namedWindow("dst", 2)
cv2.imshow("dst", dst)

cv2.waitKey()