import cv2

#打开摄像头
cap = cv2.VideoCapture(0) 

while True:
    ret,frame = cap.read() 
    if not ret:
        print("无法读取摄像头数据")
        break   
    
    #核心处理流程
    
    #1.灰度化
    #cv2.COLOR_BGR2GRAY是OpenCV中用于将彩色图像转换为灰度图像的颜色空间转换代码。
    #BGR是OpenCV默认的颜色顺序，GRAY表示灰度图像。
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)  
    
    #2.高斯模糊
    #cv2.GaussianBlur()函数用于对图像进行高斯模糊处理。
    blurred = cv2.GaussianBlur(gray,(5,5),0)
    #(5, 5) 是模糊核大小，必须是奇数；0 是标准差（自动计算）
    #去噪点，让边缘更平滑
    
    #3.Canny边缘检测
    edges = cv2.Canny(blurred,50,150)
    #cv2.Canny()函数用于执行Canny边缘检测算法。
    #edges 是输出的边缘图像；blurred 是输入的模糊  
    #图像；50 和 150 是低阈值和高阈值，用于边缘连接
    
    
    #显示窗口
    cv2.imshow("Original",frame)
    cv2.imshow("Edges",edges)
    #edges 是单通道灰度图，显示出来就是黑底白线
    
    #按q键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
#释放资源
cap.release()
cv2.destroyAllWindows()