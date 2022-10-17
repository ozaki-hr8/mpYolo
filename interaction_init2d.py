import cv2
import mediapipe as mp
import numpy as np
import csv

mp_drawing = mp.solutions.drawing_utils
mp_holistic =  mp.solutions.holistic

cap = cv2.VideoCapture(0)

obj_info = ['objx','objy']
obj_shape= ['objw','objh']
# obj_info = ['objx','objy','objw','objh']
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()

        image =cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        results = holistic.process(image)
        image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.imshow('Mediapipe' ,image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            num_coords = len(results.pose_landmarks.landmark)
            

            landmarks = ['class']
            for val in range(1, num_coords+1):
                landmarks += ['x{}'.format(val), 'y{}'.format(val), 'z{}'.format(val), 'v{}'.format(val)]

            landmarks+=obj_info

            
            
            landmarks+=['personx','persony']
            for val in range(1, num_coords+1):
                landmarks += ['pose_series_x{}'.format(val), 'pose_series_y{}'.format(val), 'pose_series_z{}'.format(val), 'pose_series_v{}'.format(val)]
            
            

            for val in range(1, num_coords+1):
                landmarks += ['distance_po{}'.format(val)]
            landmarks+=obj_shape

            with open('training_csv/train_cellphone2dj.csv',mode='w' ,newline='') as f:
                csv_writer =csv.writer(f, delimiter=',',quotechar='"',quoting=csv.QUOTE_MINIMAL)
                csv_writer.writerow(landmarks)
            break

cap.release()
cv2.destroyAllWindows()
