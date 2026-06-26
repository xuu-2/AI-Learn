import cv2
import mediapipe as mp
import time

class HandGestureDetector:
    def __init__(self):
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=2
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.results = None

    def find_hands(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def count_fingers(self, img, hand_landmarks, hand_label):
        """
        hand_label: 'Left' 左手 / 'Right' 右手
        返回伸出手指总数
        """
        lm_list = []
        h, w, c = img.shape

        for id, lm in enumerate(hand_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lm_list.append((cx, cy))

        fingers = []

        # 大拇指：左右手判断逻辑相反
        if hand_label == "Right":
            # 右手：大拇指尖x > 关节x → 伸出
            if lm_list[4][0] > lm_list[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            # 左手：大拇指尖x < 关节x → 伸出
            if lm_list[4][0] < lm_list[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

        # 食指、中指、无名指、小指（只对比Y坐标，不分左右手）
        tips_ids = [8, 12, 16, 20]
        pip_ids = [6, 10, 14, 18]
        for tip, pip in zip(tips_ids, pip_ids):
            if lm_list[tip][1] < lm_list[pip][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        total_fingers = fingers.count(1)
        return total_fingers

def main():
    cap = cv2.VideoCapture(0)
    detector = HandGestureDetector()
    pTime = 0

    while True:
        success, img = cap.read()
        if not success:
            break

        img = detector.find_hands(img)

        right_count = 0   # 右手 = 个位
        left_count = 0    # 左手 = 十位

        # 遍历两只手，区分左右手
        if detector.results.multi_hand_landmarks and detector.results.multi_handedness:
            for hand_info, hand_lm in zip(detector.results.multi_handedness, detector.results.multi_hand_landmarks):
                label = hand_info.classification[0].label
                num = detector.count_fingers(img, hand_lm, label)
                if label == "Right":
                    right_count = num
                else:
                    left_count = num

        # 组合数字，最大限制为10
        number = left_count * 10 + right_count
        if number > 10:
            number = 10

        # 画面显示
        cv2.putText(img, f"NUM: {number}", (20, 100), cv2.FONT_HERSHEY_PLAIN, 8, (0, 255, 0), 5)
        cv2.putText(img, f"左手十位:{left_count} 右手个位:{right_count}", (20, 180),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)

        # 帧率
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)

        cv2.imshow("1~10 双手手势识别", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()