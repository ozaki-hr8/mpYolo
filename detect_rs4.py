import pyrealsense2 as rs
import numpy as np
import cv2
import random
import torch
import time
model =torch.hub.load('ultralytics/yolov5','yolov5s')
model.conf = 0.5

import mediapipe as mp
import numpy as np
import os

import csv
import pickle
import pandas as pd

mp_drawing = mp.solutions.drawing_utils
mp_holistic =  mp.solutions.holistic

class Person:
    def __init__(self, hand_gesture,expression,pointing):
        self.hand_gesture = hand_gesture
        self.expression = expression
        self.pointing = pointing

hand_gesture =None

def calculate_angle(a,b,c):
    a=np.array(a)
    b=np.array(b)
    c=np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)

    if angle >180.0:
        angle =360-angle
    return angle
#hrcode


def get_mid_pos(frame,box,depth_data,randnum):
#这个函数就是简单的从给出的图片、框、深度数据、可以选择的迭代次数
    distance_list = []
    mid_pos = [(box[0] + box[2])//2, (box[1] + box[3])//2] #确定索引深度的中心像素位置左上角和右下角相加在/2
    min_val = min(abs(box[2] - box[0]), abs(box[3] - box[1])) #确定深度搜索范围
    #print(box,)
    for i in range(randnum):
        bias = random.randint(-min_val//4, min_val//4)
        dist = depth_data[int(mid_pos[1] + bias), int(mid_pos[0] + bias)]
        cv2.circle(frame, (int(mid_pos[0] + bias), int(mid_pos[1] + bias)), 4, (255,0,0), -1)
        #print(int(mid_pos[1] + bias), int(mid_pos[0] + bias))
        if dist:
            distance_list.append(dist)
    distance_list = np.array(distance_list)
    distance_list = np.sort(distance_list)[randnum//2-randnum//4:randnum//2+randnum//4] #冒泡排序+中值滤波
    #print(distance_list, np.mean(distance_list))
    return np.mean(distance_list)
def dectshow(org_img, boxs,depth_data):
#在原图像上画框和深度信息写在图像上
    img = org_img.copy()
    for box in boxs:
        cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
        dist = get_mid_pos(org_img, box, depth_data, 24)
        cv2.putText(img, box[-1] + str(dist / 1000)[:4] + "m",
                    (int(box[0]), int(box[1])), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("dec_img", img)

if __name__ == "__main__":
    # Configure depth and color streams
#这是主要是将上面1中提到的realsense在python中的调用。
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 60)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 60)
    # Start streaming
    pipeline.start(config)
    with open('body_language_ub2.pkl', 'rb') as f:
        model2 = pickle.load(f)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        hand_gesture = "Up"
        body_language_class = "None"
        pointing= "None"
        nosex =0
        nosey =0

        if view_img:
            im0 =cv2.cvtColor(im0, cv2.COLOR_BGR2RGB)
            results = holistic.process(im0)
            im0 = cv2.cvtColor(im0, cv2.COLOR_RGB2BGR)
            mp_drawing.draw_landmarks(im0,results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                                    mp_drawing.DrawingSpec(color=(80,0,0),thickness=2,circle_radius=1),
                                    mp_drawing.DrawingSpec(color=(80,256,121),thickness=2,circle_radius=1)
                                    )
            mp_drawing.draw_landmarks(im0,results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(80,22,10),thickness=2,circle_radius=4),
                                    mp_drawing.DrawingSpec(color=(80,44,121),thickness=2,circle_radius=2)
                                    )
            mp_drawing.draw_landmarks(im0,results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(121,22,76),thickness=2,circle_radius=4),
                                    mp_drawing.DrawingSpec(color=(121,44,250),thickness=2,circle_radius=2)
                                    )
            mp_drawing.draw_landmarks(im0,results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(245,117,66),thickness=2,circle_radius=4),
                                    mp_drawing.DrawingSpec(color=(245,66,230),thickness=2,circle_radius=2)
                                    )
            try:
                frames = pipeline.wait_for_frames()
                depth_frame = frames.get_depth_frame()
                color_frame = frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue
                # Convert images to numpy arrays

                depth_image = np.asanyarray(depth_frame.get_data())

                color_image = np.asanyarray(color_frame.get_data())

                results = model(color_image)
                boxs= results.pandas().xyxy[0].values
                #boxs = np.load("temp.npy",allow_pickle=True)
                dectshow(color_image, boxs, depth_image)

                # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
                depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
                # Stack both images horizontally
                images = np.hstack((color_image, depth_colormap))
                # Show images
                cv2.namedWindow("RealSense", cv2.WINDOW_AUTOSIZE)
                cv2.imshow("RealSense", images)
                landmarks2 = results.pose_landmarks.landmark

                shoulder = [landmarks2[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value].x,landmarks2[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value].y]
                elbow = [landmarks2[mp_holistic.PoseLandmark.RIGHT_ELBOW.value].x,landmarks2[mp_holistic.PoseLandmark.RIGHT_ELBOW.value].y]
                wrist = [landmarks2[mp_holistic.PoseLandmark.RIGHT_WRIST.value].x,landmarks2[mp_holistic.PoseLandmark.RIGHT_WRIST.value].y]

                nosex = landmarks2[mp_holistic.PoseLandmark.NOSE.value].x
                nosey = landmarks2[mp_holistic.PoseLandmark.NOSE.value].y

                angle = calculate_angle(shoulder, elbow, wrist)
                cv2.putText(im0, str(angle),
                               tuple(np.multiply(elbow, [640, 480]).astype(int)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA
                                    )
                if angle >100:
                    hand_gesture = "Down"
                if angle <35 and hand_gesture == "Down":
                    hand_gesture = "Up"

                pose = results.pose_landmarks.landmark
                pose_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in pose]).flatten())

                # Extract Face landmarks
                face = results.face_landmarks.landmark
                face_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in face]).flatten())

                # Concate rows
                row = pose_row+face_row
                # Make Detections
                X = pd.DataFrame([row])
                body_language_class = model2.predict(X)[0]
                body_language_prob = model2.predict_proba(X)[0]

                # Grab ear coords
                coords = tuple(np.multiply(
                                np.array(
                                    (results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_EAR].x,
                                     results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_EAR].y))
                            , [640,480]).astype(int))

                # cv2.rectangle(im0,
                #               (coords[0], coords[1]+5),
                #               (coords[0]+len(body_language_class)*20, coords[1]-30),
                #               (245, 117, 16), -1)
                # cv2.putText(im0, body_language_class, coords,
                #             cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

                # Get status box

                # cv2.rectangle(im0, (0,0), (250, 60), (245, 117, 16), -1)

                # Display Class
                landmarks = results.right_hand_landmarks.landmark
                index_finger_tip = [landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x,landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y]
                # debug
                # print(landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x,landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y)
                # print(float(x),float(x)+float(w),float(y),float(y)+float(h))
                # debug
                if (float(x) < landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x) and (landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x< float(x)+float(w)) and (float(y) < landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y) and (landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y< float(y)+float(h)):
                    # os.system("osascript -e 'display notification \"Pointing Cell Phone\"'")
                    pointing = "Cell Phone"
                if (float(x2) < landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x) and (landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x< float(x2)+float(w2)) and (float(y2) < landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y) and (landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y< float(y2)+float(h2)):
                    # os.system("osascript -e 'display notification \"Pointing Book\"'")
                    pointing = "Book"

            except:
                pass
            hval = im0.shape[0]
            wval = im0.shape[1]
            cv2.rectangle(im0,(wval-200,0),(wval,400),(245,117,16),-1)
            # cv2.putText(im0,'REPS',(15,12),
            #             cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1,cv2.LINE_AA)
            # cv2.putText(im0,str(counter),
            #             (10,60),
            #             cv2.FONT_HERSHEY_SIMPLEX,2,(255,255,255),2,cv2.LINE_AA)

            cv2.putText(im0,'Coords',(wval-135,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1,cv2.LINE_AA)
            cv2.putText(im0,str(nosex),(wval-190,50),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),2,cv2.LINE_AA)
            cv2.putText(im0,str(nosey),(wval-190,80),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),2,cv2.LINE_AA)

            cv2.putText(im0,'Gesture',(wval-135,110),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1,cv2.LINE_AA)
            cv2.putText(im0,hand_gesture,(wval-190,160),cv2.FONT_HERSHEY_SIMPLEX,2,(255,255,255),2,cv2.LINE_AA)
            cv2.putText(im0, 'Expression', (wval-135,200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(im0, body_language_class, (wval-190,250), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)


            # Display Probability
            # cv2.putText(im0, 'PROB', (wval-175,80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            # cv2.putText(im0, str(round(body_language_prob[np.argmax(body_language_prob)],2)), (wval-175,120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.putText(im0, 'Pointing', (wval-135,290), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(im0,pointing,(wval-190,340),cv2.FONT_HERSHEY_SIMPLEX,2,(255,255,255),2,cv2.LINE_AA)
            # mp_drawing.draw_landmarks(im0, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            #                         mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
            #                         mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
            cv2.imshow('mpYolo', im0)
            # cv2.waitKey(1)  # 1 millisecond
            person1 = Person(hand_gesture,body_language_class,pointing)
            print(person1.hand_gesture,person1.expression,person1.pointing)

            pipeline.stop()
