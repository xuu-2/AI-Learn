import cv2
import mediapipe as mp
import time

# 手部追踪类，封装MediaPipe手部检测功能
class HandDetector:
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        # 摄像头模式：False=视频流连续追踪，True=静态图片检测
        self.mode = mode
        # 最多同时识别几只手
        self.maxHands = maxHands
        # 手部检测置信度阈值，大于0.5才判定为手
        self.detectionCon = detectionCon
        # 手部追踪置信度阈值，大于0.5才继续追踪同一双手
        self.trackCon = trackCon

        # 初始化MediaPipe手部解决方案
        self.mpHands = mp.solutions.hands
        # 创建手部检测对象
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        # 用于绘制手部关键点和连接线
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):
        # MediaPipe只接收RGB图像，OpenCV读取的是BGR，需要颜色转换
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 把图像送入模型，进行手部识别
        self.results = self.hands.process(imgRGB)

        # 如果识别到了手
        if self.results.multi_hand_landmarks:
            # 遍历每一只检测到的手
            for handLms in self.results.multi_hand_landmarks:
                # draw=True时，在画面上画出21个关键点和手指连线
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        # 用来存放21个关键点的编号与像素坐标
        lmList = []
        # 如果检测到手
        if self.results.multi_hand_landmarks:
            # 选择第handNo只手（默认第0只，也就是第一只手）
            myHand = self.results.multi_hand_landmarks[handNo]
            # 遍历这只手的21个关键点
            for id, lm in enumerate(myHand.landmark):
                # 获取图像高、宽、通道数
                h, w, c = img.shape
                # 把0~1之间的归一化坐标转为图片实际像素坐标
                cx, cy = int(lm.x * w), int(lm.y * h)
                # 将关键点编号+xy坐标存入列表
                lmList.append((id, cx, cy))
                # draw=True时，在关键点上画蓝色实心圆
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        return lmList

# 主函数（顶格，和class同级）
def main():
    # 创建手部检测器实例
    detector = HandDetector()

    # 打开电脑默认摄像头
    cap = cv2.VideoCapture(0)

    # 用来计算帧率FPS
    pTime = 0

    while True:
        # 读取摄像头每一帧画面
        success, img = cap.read()
        if not success:
            print("摄像头读取失败")
            break

        # 执行手部检测，绘制手型骨架
        img = detector.findHands(img)

        # 获取关键点坐标，关闭绘制圆圈，只获取数据
        lmList = detector.findPosition(img, draw=False)

        # 如果成功识别到手部关键点
        if len(lmList) != 0:
            # 打印第8号点（食指指尖）的像素坐标
            print(f"食指指尖坐标: {lmList[8]}")

        # 计算实时帧率
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)

        cv2.imshow("Hand Tracking", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# 程序入口（顶格，写在整个文件最后）
if __name__ == "__main__":
    main()