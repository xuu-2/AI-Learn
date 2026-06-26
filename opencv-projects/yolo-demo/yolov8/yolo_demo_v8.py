from ultralytics import YOLO
import cv2

# 加载模型
#yolov8n.pt代表Nano版本，适合普通电脑或树莓派实时运行
# 如果是yolo v5或v8x则代表更大更准但更慢的模型
model = YOLO('yolov8n.pt')

# 打开摄像头
cap = cv2.VideoCapture(0)

print("开始检测... 按 'q' 退出")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 核心推理
    # model.predict() 自动完成了：预处理、神经网络计算、后处理
    # save=False: 不保存图片到硬盘
    # verbose=False: 不在控制台打印每一帧的日志，保持清爽
    # results = model.predict(frame, save=False, verbose=False)
    
    results = model.track(frame, save=False, verbose=False) #改良目标跟踪版本
    

    # 绘制结果
    # YOLOv8 提供了一个超级好用的plot()方法
    # 它会自动把框、类别名、置信度画在图片上，并返回画好的一张图
    # results[0]代表当前这一帧的检测结果
    annotated_frame = results[0].plot()

    # 显示画面 
    cv2.imshow("YOLOv8 Real-Time", annotated_frame)

    # 按 'q' 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()