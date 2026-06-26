import cv2

cap = cv2.VideoCapture(0) # 0 is the default camera 默认摄像头

while True:
    ret,frame = cap.read() # 读取摄像头数据 （ret 是是否读取成功，frame 是当前帧图像）
    
    if not ret:
        print("无法读取摄像头数据")
        break
    
    cv2.imshow("Camera Demo",frame) # 显示摄像头图像,在窗口中显示当前帧
    
    if cv2.waitKey(1) & 0xFF == ord('q'): # 按 'q' 键退出（waitKey 等待按键，参数是毫秒数，这里等 1ms）
        break 
    
# 释放资源并关闭窗口
cap.release() # 释放摄像头资源
cv2.destroyAllWindows() # 关闭所有 OpenCV 窗口