import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret,frame = cap.read()
    if not ret:
        break
    
    #核心处理流程
    
    #1.将BGR图像转换为HSV图像
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    #把opencv的BGR图像转换为HSV图像，HSV图像的三个通道分别是色调、饱和度、明度
    
    #2.定义颜色范围
    lower_blue = np.array([100,50,50])
    upper_blue = np.array([130,255,255])
    
    #3.根据颜色范围创建掩膜(mask)
    mask = cv2.inRange(hsv,lower_blue,upper_blue)
    #inRange函数会将hsv图像中在lower_blue和upper_blue范围内的像素设置为255（白色）
    #其他像素设置为0（黑色）
    
    #4.使用掩膜提取原图像中的颜色区域(Bitwise AND操作)
    result = cv2.bitwise_and(frame,frame,mask=mask)
    #bitwise_and函数会将原图像frame和掩膜mask进行按位与操作
    # 得到只包含蓝色区域的图像result
    
    #显示结果  
    cv2.imshow('frame',frame)
    cv2.imshow('mask',mask) #黑白掩膜图 白色是被识别到的颜色
    cv2.imshow('result',result) #提取出的颜色区域图像
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()