import cv2
import numpy as np
from scipy.spatial import distance as dist

# 定义一个简单的跟踪器类
# 把“记忆”和“逻辑”封装在一起，否则变量会乱飞。
class SimpleTracker:
    def __init__(self, max_disappeared=50):
        # nextObjectID: 下一个要分配的 ID 号码 (从 0 开始)
        self.nextObjectID = 0
        # objects: 字典，用来存当前活着的物体 {ID: (x, y)}
        self.objects = {}
        # disappeared: 字典，记录某个 ID 连续多少帧没出现了 {ID: count}
        self.disappeared = {}
        # max_disappeared: 如果一个物体连续 50 帧都没被检测到，我们就把它删了（防止内存溢出）
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        """注册一个新物体:给它发个身份id并记下它的位置"""
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        """注销一个物体：它消失了太久，我们把它从内存里删掉"""
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        """
        核心更新函数：每一帧都要调用一次。
        输入:rects 是当前帧检测到的所有方框列表 [(x, y, w, h), ...]
        """
        # 如果这一帧什么都没检测到
        if len(rects) == 0:
            # 把所有现存物体的“消失计数”都 +1
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                # 如果消失太久，就注销它
                if self.disappeared[objectID] > self.max_disappeared:
                    self.deregister(objectID)
            # 返回当前的物体状态
            return self.objects

        #关键步骤：计算当前帧所有方框的中心点 
        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x, y, w, h)) in enumerate(rects):
            cX = int(x + (w * 0.5))  # 中心点 X = 左上角 X + 宽度的一半
            cY = int(y + (h * 0.5))  # 中心点 Y = 左上角 Y + 高度的一半
            inputCentroids[i] = (cX, cY)

        # 如果目前还没有跟踪任何物体（第一帧），直接全部注册
        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)):
                self.register(inputCentroids[i])

        # 核心算法：匹配旧物体和新检测到的点 
        else:
            # 获取旧物体的 ID 列表和它们的位置
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())

            # 计算“旧位置”和“新位置”之间的距离矩阵
            # D[i][j] 表示 第 i 个旧物体 和 第 j 个新检测点 的距离
            D = dist.cdist(np.array(objectCentroids), inputCentroids)

            # 我们需要找到距离最近的配对。
            # 简单的做法：按行排序（找每个旧物体最近的新点），再按列排序（确保唯一性）。
            # 这里为了代码易读，我们用一种贪心策略：
            # 1. 找到整个矩阵里最小的距离值
            # 2. 把这两个点配对
            # 3. 把这一行这一列删掉
            # 4. 重复直到没有点可配

            rows = D.min(axis=1).argsort()   # 按行最小值的索引排序
            cols = D.argmin(axis=1)[rows]    # 对应的列索引

            usedRows = set()
            usedCols = set()

            # 开始配对循环
            for (row, col) in zip(rows, cols):
                # 如果这一行或这一列已经被用过了，跳过
                if row in usedRows or col in usedCols:
                    continue

                # 找到 更新这个ID的位置为新的中心点
                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0 # 重置消失计数

                # 标记已使用
                usedRows.add(row)
                usedCols.add(col)

            # 处理剩下的未匹配项（可能是新出现的物体，也可能是跟丢的物体）
            # 实际工程中需要判断是新增还是丢失，这里简化为：
            # 没匹配上的新点 -> 注册新 ID；没匹配上的旧 ID -> 消失计数+1)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)

            # 如果有新检测到的点没被匹配（说明是新物体）
            if D.shape[0] >= D.shape[1]:
                for row in unusedRows:
                    self.disappeared[objectIDs[row]] += 1

            else:
                for col in unusedCols:
                    self.register(inputCentroids[col])

        return self.objects


# --- 主程序入口 ---
def main():
    cap = cv2.VideoCapture(0)
    tracker = SimpleTracker()

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 模拟检测过程
        # 我们假设检测到了一个红色的物体
        #hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        #lower_red = np.array([0, 120, 70])
        #upper_red = np.array([10, 255, 255])
        #mask = cv2.inRange(hsv, lower_red, upper_red)
        
        #蓝色
        hsv = cv2.cvtColor
        lower_blue = np.array([100, 120, 70])
        upper_blue = np.array([130, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        #黄色
        #hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        #lower_yellow = np.array([20, 100, 100])
        #upper_yellow = np.array([30, 255, 255])
        #mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        rects = [] # 存放这一帧所有的 (x, y, w, h)
        for c in contours:
            area = cv2.contourArea(c)
            if area > 500: # 过滤掉太小的噪点
                (x, y, w, h) = cv2.boundingRect(c)
                rects.append((x, y, w, h))

        # 把这一帧的方框扔给跟踪器去更新
        objects = tracker.update(rects)

        # 画出来
        for (objectID, centroid) in objects.items():
            text = "ID {}".format(objectID)
            # 在中心点画个圈
            cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 255, 0), -1)
            # 写上 ID 号
            cv2.putText(frame, text, (centroid[0] - 10, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # 画个方框示意（虽然跟踪器只记住了点，但我们可以根据点反推大概位置，或者结合 rects 画）
            # 这里简单起见，只在质心画点

        cv2.imshow("Tracking Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()