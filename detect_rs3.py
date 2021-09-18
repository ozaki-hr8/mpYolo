# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Run inference on images, videos, directories, streams, etc.
Usage:
    $ python path/to/detect.py --source path/to/img.jpg --weights yolov5s.pt --img 640
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn

FILE = Path(__file__).absolute()
sys.path.append(FILE.parents[0].as_posix())  # add yolov5/ to path

from models.experimental import attempt_load
from utils.datasets_mp import LoadStreams, LoadImages
from utils.general import check_img_size, check_requirements, check_imshow, colorstr, non_max_suppression, \
    apply_classifier, scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path, save_one_box
from utils.plots import colors, plot_one_box
from utils.torch_utils import select_device, load_classifier, time_sync

#hrcode
import mediapipe as mp
import numpy as np
import os

import csv
import pickle
import pandas as pd

import random
import pyrealsense2 as rs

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

@torch.no_grad()
def run(weights='yolov5s.pt',  # model.pt path(s)
        source='data/images',  # file/dir/URL/glob, 0 for webcam
        imgsz=640,  # inference size (pixels)
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img=False,  # show results
        save_txt=False,  # save results to *.txt
        save_conf=False,  # save confidences in --save-txt labels
        save_crop=False,  # save cropped prediction boxes
        nosave=False,  # do not save images/videos
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        augment=False,  # augmented inference
        visualize=False,  # visualize features
        update=False,  # update all models
        project='runs/detect',  # save results to project/name
        name='exp',  # save results to project/name
        exist_ok=False,  # existing project/name ok, do not increment
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        tfl_int8=False,  # INT8 quantized TFLite model
        ):
    save_img = not nosave and not source.endswith('.txt')  # save inference images
    webcam = source.isnumeric() or source.endswith('.txt') or source.lower().startswith(
        ('rtsp://', 'rtmp://', 'http://', 'https://'))

    # Directories
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)  # increment run
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

    # Initialize
    set_logging()
    device = select_device(device)
    half &= device.type != 'cpu'  # half precision only supported on CUDA

    # Load model
    w = weights[0] if isinstance(weights, list) else weights
    classify, suffix = False, Path(w).suffix.lower()
    pt, onnx, tflite, pb, saved_model = (suffix == x for x in ['.pt', '.onnx', '.tflite', '.pb', ''])  # backend
    stride, names = 64, [f'class{i}' for i in range(1000)]  # assign defaults
    if pt:
        model = attempt_load(weights, map_location=device)  # load FP32 model
        #hrcode debug
        # print (model.names.index("book"))
        #hrcode debug
        stride = int(model.stride.max())  # model stride
        names = model.module.names if hasattr(model, 'module') else model.names  # get class names
        if half:
            model.half()  # to FP16
        if classify:  # second-stage classifier
            modelc = load_classifier(name='resnet50', n=2)  # initialize
            modelc.load_state_dict(torch.load('resnet50.pt', map_location=device)['model']).to(device).eval()
    elif onnx:
        check_requirements(('onnx', 'onnxruntime'))
        import onnxruntime
        session = onnxruntime.InferenceSession(w, None)
    else:  # TensorFlow models
        check_requirements(('tensorflow>=2.4.1',))
        import tensorflow as tf
        if pb:  # https://www.tensorflow.org/guide/migrate#a_graphpb_or_graphpbtxt
            def wrap_frozen_graph(gd, inputs, outputs):
                x = tf.compat.v1.wrap_function(lambda: tf.compat.v1.import_graph_def(gd, name=""), [])  # wrapped import
                return x.prune(tf.nest.map_structure(x.graph.as_graph_element, inputs),
                               tf.nest.map_structure(x.graph.as_graph_element, outputs))

            graph_def = tf.Graph().as_graph_def()
            graph_def.ParseFromString(open(w, 'rb').read())
            frozen_func = wrap_frozen_graph(gd=graph_def, inputs="x:0", outputs="Identity:0")
        elif saved_model:
            model = tf.keras.models.load_model(w)
        elif tflite:
            interpreter = tf.lite.Interpreter(model_path=w)  # load TFLite model
            interpreter.allocate_tensors()  # allocate
            input_details = interpreter.get_input_details()  # inputs
            output_details = interpreter.get_output_details()  # outputs
    imgsz = check_img_size(imgsz, s=stride)  # check image size

    # Dataloader
    if webcam:
        view_img = check_imshow()
        cudnn.benchmark = True  # set True to speed up constant image size inference
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt)
        bs = len(dataset)  # batch_size
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt)
        bs = 1  # batch_size
    vid_path, vid_writer = [None] * bs, [None] * bs

    # Run inference
    if pt and device.type != 'cpu':
        model(torch.zeros(1, 3, *imgsz).to(device).type_as(next(model.parameters())))  # run once
    t0 = time.time()
    for path, img, im0s, vid_cap in dataset:
        if onnx:
            img = img.astype('float32')
        else:
            img = torch.from_numpy(img).to(device)
            img = img.half() if half else img.float()  # uint8 to fp16/32
        img = img / 255.0  # 0 - 255 to 0.0 - 1.0
        if len(img.shape) == 3:
            img = img[None]  # expand for batch dim

        # Inference
        t1 = time_sync()
        if pt:
            visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
            pred = model(img, augment=augment, visualize=visualize)[0]
        elif onnx:
            pred = torch.tensor(session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: img}))
        else:  # tensorflow model (tflite, pb, saved_model)
            imn = img.permute(0, 2, 3, 1).cpu().numpy()  # image in numpy
            if pb:
                pred = frozen_func(x=tf.constant(imn)).numpy()
            elif saved_model:
                pred = model(imn, training=False).numpy()
            elif tflite:
                if tfl_int8:
                    scale, zero_point = input_details[0]['quantization']
                    imn = (imn / scale + zero_point).astype(np.uint8)
                interpreter.set_tensor(input_details[0]['index'], imn)
                interpreter.invoke()
                pred = interpreter.get_tensor(output_details[0]['index'])
                if tfl_int8:
                    scale, zero_point = output_details[0]['quantization']
                    pred = (pred.astype(np.float32) - zero_point) * scale
            pred[..., 0] *= imgsz[1]  # x
            pred[..., 1] *= imgsz[0]  # y
            pred[..., 2] *= imgsz[1]  # w
            pred[..., 3] *= imgsz[0]  # h
            pred = torch.tensor(pred)

        # NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
        t2 = time_sync()

        # Second-stage classifier (optional)
        if classify:
            pred = apply_classifier(pred, modelc, img, im0s)

        # Process predictions
        for i, det in enumerate(pred):  # detections per image
            if webcam:  # batch_size >= 1
                p, s, im0, frame = path[i], f'{i}: ', im0s[i].copy(), dataset.count
            else:
                p, s, im0, frame = path, '', im0s.copy(), getattr(dataset, 'frame', 0)

            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # img.jpg
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')  # img.txt
            s += '%gx%g ' % img.shape[2:]  # print string
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            imc = im0.copy() if save_crop else im0  # for save_crop
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()  # detections per class
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    if save_txt:  # Write to file
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                        line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
                        with open(txt_path + '.txt', 'a') as f:
                            f.write(('%g ' * len(line)).rstrip() % line + '\n')
                        #hrcode
                        rst = ('%g ' * len(line)).rstrip() % line + '\n'
                        rstlist = rst.split()
                        obj = rstlist[0]
                        # print(rstlist)
                        hval = im0.shape[0]
                        wval = im0.shape[1]
                        if obj == '67': #cell phone
                            x = float(xyxy[0]) / wval
                            y = float(xyxy[1]) / hval
                            w = float(xyxy[2] - xyxy[0]) / wval
                            h = float(xyxy[3] - xyxy[1]) / hval
                        if obj == '73': #book
                            x2 = float(xyxy[0]) / wval
                            y2 = float(xyxy[1]) / hval
                            w2 = float(xyxy[2] - xyxy[0]) / wval
                            h2 = float(xyxy[3] - xyxy[1]) / hval
                        #hrcode

                    if save_img or save_crop or view_img:  # Add bbox to image
                        c = int(cls)  # integer class
                        label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                        im0 = plot_one_box(xyxy, im0, label=label, color=colors(c, True), line_width=line_thickness)
                        if save_crop:
                            save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg', BGR=True)

            # Print time (inference + NMS)
            print(f'{s}Done. ({t2 - t1:.3f}s)')

            # Stream results

            #hrcode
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
            #hrcode

            # Save results (image with detections)
            if save_img:
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                else:  # 'video' or 'stream'
                    if vid_path[i] != save_path:  # new video
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path += '.mp4'
                        vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    vid_writer[i].write(im0)

    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ''
        print(f"Results saved to {colorstr('bold', save_dir)}{s}")

    if update:
        strip_optimizer(weights)  # update model (to fix SourceChangeWarning)

    print(f'Done. ({time.time() - t0:.3f}s)')


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov5s.pt', help='model.pt path(s)')
    parser.add_argument('--source', type=str, default='data/images', help='file/dir/URL/glob, 0 for webcam')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size h,w')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='show results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--save-crop', action='store_true', help='save cropped prediction boxes')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--visualize', action='store_true', help='visualize features')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--line-thickness', default=3, type=int, help='bounding box thickness (pixels)')
    parser.add_argument('--hide-labels', default=False, action='store_true', help='hide labels')
    parser.add_argument('--hide-conf', default=False, action='store_true', help='hide confidences')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--tfl-int8', action='store_true', help='INT8 quantized TFLite model')
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    return opt


def main(opt):
    print(colorstr('detect: ') + ', '.join(f'{k}={v}' for k, v in vars(opt).items()))
    check_requirements(exclude=('tensorboard', 'thop'))
    run(**vars(opt))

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
    opt = parse_opt()
    main(opt)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 60)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 60)
    # Start streaming
    pipeline.start(config)
    print('aaaaaaaa')
    try:
        while True:
            # Wait for a coherent pair of frames: depth and color
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue
            # Convert images to numpy arrays

            depth_image = np.asanyarray(depth_frame.get_data())

            color_image = np.asanyarray(color_frame.get_data())

            # results = model2(color_image)
            # boxs= results.pandas().xyxy[0].values
            # #boxs = np.load("temp.npy",allow_pickle=True)
            # dectshow(color_image, boxs, depth_image)
            #
            # # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
            # depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            # # Stack both images horizontally
            # images = np.hstack((color_image, depth_colormap))
            # # Show images
            # cv2.namedWindow("RealSense", cv2.WINDOW_AUTOSIZE)
            # cv2.imshow("RealSense", images)
            # key = cv2.waitKey(1)
            # # Press esc or "q" to close the image window
            # if key & 0xFF == ord("q") or key == 27:
            #     cv2.destroyAllWindows()
            #     break
    finally:
        # Stop streaming
        pipeline.stop()
