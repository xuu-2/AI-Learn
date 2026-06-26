import cv2
import time

def start_face_detection():
    #加载预训练模型
    #OpenCV 训练好的 Haar Cascade 人脸模型
    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    #OpenCV 训练好的 Haar Cascade 眼睛模型
    eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
    
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return
    
    #设置摄像头分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    prev_time = 0
    
    print("Press 'q' to exit the face detection.")
    
    while True:
        curr_time = time.time()
        ret, frame = cap.read() #实时读取每一帧
        
        if not ret:
            print("Error: Could not read frame.")
            break
        
        # 为了提高速度，通常将图片转为灰度图进行检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 
        
        # 检测函数是 Haar 算法的核心调用
        # scaleFactor: 图像缩放比例 (应对远近不同的人脸)
        # minNeighbors: 至少检测到多少次重叠才认为是人脸 (值越大越严格，误报越少)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)  #在检测到的人脸周围画一个蓝色矩形框
            #在检测到的人脸上方显示文字
            cv2.putText(frame, 'Face Detected', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2) 

            #人脸区域内检测眼睛 进一步优化
            # 裁剪出人脸区域的灰度图和原图
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # 在 ROI 区域内寻找眼睛
            eyes = eye_cascade.detectMultiScale(roi_gray)

            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 0, 255), 2)
                cv2.putText(roi_color, 'Eye', (ex, ey - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
        
        # 计算并显示FPS 
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # 窗口只在每一帧末尾刷新一次，不要放进for循环
        cv2.imshow('Face Detection',frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # 摄像头与窗口释放，必须放在while循环外面
    cap.release()
    cv2.destroyAllWindows()

# 主程序入口放在函数外部
if __name__ == "__main__":
    start_face_detection()