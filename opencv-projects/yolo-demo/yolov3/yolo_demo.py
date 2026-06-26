import cv2
import numpy as np
import time

# 加载类别名称
# strip() 去除换行符，得到 ['person', 'bicycle', 'car', ...]
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# 加载预训练模型
# readNetFromDarknet 是专门用来读取YOLO格式模型的函数
# 它会把cfg和weights结合起来
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")

# 获取输出层的名称 (YOLO有三个不同尺度的输出层，用于检测大、中、小物体)
layer_names = net.getLayerNames()
# getUnconnectedOutLayers 返回的是索引，我们需要把它转换成层名字
# 不同版本的 OpenCV 返回值格式可能不同，这里做了兼容处理
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# 生成随机颜色，给不同的物体画不同颜色的框
colors = np.random.uniform(0, 255, size=(len(classes), 3))

cap = cv2.VideoCapture(0)

print("模型加载完毕，开始检测...")

while True:
    start_time = time.time() # 记录开始时间，用于计算 FPS

    # 读取与预处理
    ret, frame = cap.read()
    if not ret:
        break

    height, width, channels = frame.shape

    # 关键步骤:blobFromImage
    # 神经网络不能直接吃原始图片，需要转换格式：
    # 1. 缩放尺寸 (416x416 是YOLOv3的标准输入大小)
    # 2. 归一化 (除以 255.0，把像素值从 0-255 变成 0-1)
    # 3. 交换通道 (OpenCV 是BGR，模型训练时通常是 RGB)
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)

    # 将处理好的数据喂给网络
    net.setInput(blob)

    #前向传播
    # 运行网络，获取三个输出层的检测结果
    # outs是一个列表，里面包含了所有检测到的框、置信度等原始数据
    outs = net.forward(output_layers)

    # 后处理

    # 定义存放结果的列表
    class_ids = [] # 存放物体类别的 ID (比如 0 代表人)
    confidences = [] # 存放置信度 (比如 0.95 代表 95% 确定)
    boxes = [] # 存放框的坐标 [x, y, w, h]

    # 遍历三个输出层的所有检测结果
    for out in outs:
        for detection in out:
            # detection是一个数组，前4个是坐标，第5个开始是各类别的概率
            scores = detection[5:] # 取出所有类别的概率
            class_id = np.argmax(scores) # 找出概率最大的那个类别的ID
            confidence = scores[class_id] # 取出这个最大概率的值

            # 过滤掉置信度太低的检测
            if confidence > 0.5:
                #YOLO输出的是相对坐标，需要还原成图片的实际像素坐标
                center_x = int(detection[0] * width)  # 中心点X=横向占比×图片总宽度
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # 计算矩形左上角的坐标 因为我们要画框，需要左上角
                x = int(center_x - w / 2) # 左上角x =中心点x -方框宽度的一半
                y = int(center_y - h / 2)

                # 存入列表
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # 关键步骤:非极大值抑制
    # 问题：同一个物体，可能会检测到好几个重叠的框。
    # 解决：NMS算法会保留置信度最高的那个框，把周围重叠的多余框删掉。
    # cv2.dnn.NMSBoxes是OpenCV提供的现成工具
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    # 0.5是置信度阈值，0.4是NMS阈值 (重叠度超过0.4就认为是重复的)

    # 绘制结果
    if len(indices) > 0:
        # 遍历经过NMS筛选后的索引
        for i in indices.flatten(): # flatten把数组展平，方便遍历
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]]) # 获取类别名字
            confidence = confidences[i]

            # 画矩形框
            color = colors[class_ids[i]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # 画文字背景
            cv2.rectangle(frame, (x, y - 25), (x + w, y), color, cv2.FILLED)
            # 写上类别名和置信度
            cv2.putText(frame, f"{label} {int(confidence*100)}%", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # 显示FPS
    elapsed_time = time.time() - start_time
    fps = 1 / elapsed_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("YOLO Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()