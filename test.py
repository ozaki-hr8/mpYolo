#インタラクション深度キャプチャー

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
from utils.general import check_img_size, check_requirements, check_imshow, colorstr, non_max_suppression, \
    apply_classifier, scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path, save_one_box
from utils.plots import colors, plot_one_box
from utils.torch_utils import select_device, load_classifier, time_sync

#hrcode_start
from utils.datasets_rs import LoadImages, LoadRealSense
import mediapipe as mp
import pickle
import os
import csv
import pandas as pd
import pyrealsense2 as rs

mp_drawing = mp.solutions.drawing_utils
mp_holistic =  mp.solutions.holistic

with open('body_language_ub2.pkl', 'rb') as f:
    model2 = pickle.load(f)

class Person:
    def __init__(self, hand_gesture,expression,pointing):
        self.hand_gesture = hand_gesture
        self.expression = expression
        self.pointing = pointing

def calculate_angle(a,b,c):
    a=np.array(a)
    b=np.array(b)
    c=np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)

    if angle >180.0:
        angle =360-angle
    return angle
#hrcode_end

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
        #hrcode_start
        dataset = LoadRealSense(source, img_size=imgsz, width=640, height=480, fps=30, stride=stride, auto=pt)
        #hrcode_end
        bs = len(dataset)  # batch_size
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt)
        bs = 1  # batch_size
    vid_path, vid_writer = [None] * bs, [None] * bs

    # Run inference
    if pt and device.type != 'cpu':
        model(torch.zeros(1, 3, *imgsz).to(device).type_as(next(model.parameters())))  # run once
    t0 = time.time()

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for path, depth, distance, depth_scale, img, im0s, vid_cap in dataset:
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
                            #hrcode_start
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
                                z = dataset.depth_frame.get_distance(round(wval*(x+w/2)), round(hval*(y+h/2)))
                            if obj == '73': #book
                                x2 = float(xyxy[0]) / wval
                                y2 = float(xyxy[1]) / hval
                                w2 = float(xyxy[2] - xyxy[0]) / wval
                                h2 = float(xyxy[3] - xyxy[1]) / hval
                                z2 = dataset.depth_frame.get_distance(round(wval*(x2+w2/2)), round(hval*(y2+h2/2)))
                            #hrcode_end

                        if save_img or save_crop or view_img:  # Add bbox to image
                            c = int(cls)  # integer class
                            label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                            im0 = plot_one_box(xyxy, im0, label=label, color=colors(c, True), line_width=line_thickness)
                            depth = plot_one_box(xyxy, depth, label=label, color=colors(c, True), line_width=line_thickness)
                            if save_crop:
                                save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg', BGR=True)

                #hrcode_start
                hand_gesture = "Down"
                body_language_class = "None"
                pointing= "None"
                nosex =0
                nosey =0
                nosez =0
                pcolor = (255,0,0)
                nosex_cm = 0
                nosey_cm = 0
                nosez = 0
                nosexreal=0
                coords =(nosex_cm,nosey_cm,nosez)
                # Stream results
                if view_img:
                    im1 = cv2.imread("ispace.png")
                    im0 =cv2.cvtColor(im0, cv2.COLOR_BGR2RGB)
                    im0.flags.writeable = False
                    results = holistic.process(im0)
                    im0.flags.writeable = True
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
                    mp_drawing.draw_landmarks(depth,results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                                            mp_drawing.DrawingSpec(color=(80,0,0),thickness=2,circle_radius=1),
                                            mp_drawing.DrawingSpec(color=(80,256,121),thickness=2,circle_radius=1)
                                            )
                    mp_drawing.draw_landmarks(depth,results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                            mp_drawing.DrawingSpec(color=(80,22,10),thickness=2,circle_radius=4),
                                            mp_drawing.DrawingSpec(color=(80,44,121),thickness=2,circle_radius=2)
                                            )
                    mp_drawing.draw_landmarks(depth,results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                            mp_drawing.DrawingSpec(color=(121,22,76),thickness=2,circle_radius=4),
                                            mp_drawing.DrawingSpec(color=(121,44,250),thickness=2,circle_radius=2)
                                            )
                    mp_drawing.draw_landmarks(depth,results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                            mp_drawing.DrawingSpec(color=(245,117,66),thickness=2,circle_radius=4),
                                            mp_drawing.DrawingSpec(color=(245,66,230),thickness=2,circle_radius=2)
                                            )
                    try:
                        hval = im0.shape[0]
                        wval = im0.shape[1]
                        pose = results.pose_landmarks.landmark
                        shoulder = [pose[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value].x,pose[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value].y]
                        elbow = [pose[mp_holistic.PoseLandmark.RIGHT_ELBOW.value].x,pose[mp_holistic.PoseLandmark.RIGHT_ELBOW.value].y]
                        wrist = [pose[mp_holistic.PoseLandmark.RIGHT_WRIST.value].x,pose[mp_holistic.PoseLandmark.RIGHT_WRIST.value].y]

                        #3d coords of users
                        nosex = round(wval*pose[mp_holistic.PoseLandmark.NOSE.value].x)
                        nosex_cm = round(0.026458333333333*nosex)
                        nosey = round(hval*pose[mp_holistic.PoseLandmark.NOSE.value].y)
                        nosey_cm = round(0.026458333333333*nosey)
                        nosez = round(dataset.depth_frame.get_distance(nosex, nosey)*100)
                        nosexreal=round(450*(wval-nosex)/wval)
                        angle = calculate_angle(shoulder, elbow, wrist)
                        index_finger_tipx = pose[mp_holistic.PoseLandmark.RIGHT_INDEX.value].x
                        index_finger_tipy = pose[mp_holistic.PoseLandmark.RIGHT_INDEX.value].y
                        index_finger_tipz = dataset.depth_frame.get_distance(round(index_finger_tipx*wval),round(index_finger_tipy*hval))

                        coords1 = tuple(np.multiply(np.array((index_finger_tipx,index_finger_tipy)), [640,480]).astype(int))
                        print(x*wval,y*hval,w,h)
                        # coords2 = tuple(np.multiply(np.array(), [640,480]).astype(int))
                        cv2.putText(im0, f'{round(index_finger_tipz*100)}m', coords1,
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.putText(im0, f'{round(z*100)}m', (round((float(x)+float(w)/2)*wval),round((float(y)+float(h)/2)*hval)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                        cv2.putText(depth, f'{round(index_finger_tipz*100)}m', coords1,
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.putText(depth, f'{round(z*100)}m', (round((float(x)+float(w)/2)*wval),round((float(y)+float(h)/2)*hval)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

                        if angle >100:
                            hand_gesture = "Down"
                        elif angle <55 and hand_gesture == "Down":
                            hand_gesture = "Up"
                        else:
                            pass
                    except:
                        pass



                        # hand = results.right_hand_landmarks.landmark

                        # debug
                        # print(landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].x,landmarks[mp_holistic.HandLandmark.INDEX_FINGER_TIP.value].y)
                        # print(float(x),float(x)+float(w),float(y),float(y)+float(h))
                        # debug
                    try:
                        # print(index_finger_tipx,float(x),float(x)+float(w),float(y),float(y)+float(h),index_finger_tipy)
                        if (float(x) < index_finger_tipx) and (index_finger_tipx< float(x)+float(w)) and (float(y) < index_finger_tipy) and (index_finger_tipy< float(y)+float(h)):
                            # os.system("osascript -e 'display notification \"Pointing Cell Phone\"'")
                            pointing = "Cell Phone"
                        # elif (float(x2) < index_finger_tipx) and (index_finger_tipx< float(x2)+float(w2)) and (float(y2) < index_finger_tipy) and (index_finger_tipy< float(y2)+float(h2)) and (float(z2-0.05)<float(index_finger_tipz)) and (float(index_finger_tipz)<float(z2+0.05)):
                        #     # os.system("osascript -e 'display notification \"Pointing Book\"'")
                        #     pointing = "Book"
                        else:
                            pass
                    except:
                        pass

                    try:
                        pose_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in pose]).flatten())
                        face = results.face_landmarks.landmark
                        face_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in face]).flatten())
                        row = pose_row+face_row
                        X = pd.DataFrame([row])
                        body_language_class = model2.predict(X)[0]
                        body_language_prob = model2.predict_proba(X)[0]

                    except:
                        pass
                    hval = im0.shape[0]
                    wval = im0.shape[1]
                    cv2.rectangle(im0,(wval-200,0),(wval,400),(245,117,16),-1)
                    cv2.putText(im0,'Coords',(wval-135,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1,cv2.LINE_AA)
                    cv2.putText(im0,f'({nosex_cm} , {nosey_cm} , {nosez})',(wval-190,50),cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2,cv2.LINE_AA)
                    cv2.putText(im0,'Gesture',(wval-135,110),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1,cv2.LINE_AA)
                    cv2.putText(im0,hand_gesture,(wval-190,160),cv2.FONT_HERSHEY_SIMPLEX,2,(255,255,255),2,cv2.LINE_AA)
                    cv2.putText(im0, 'Expression', (wval-135,200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.putText(im0, body_language_class, (wval-190,250), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(im0, 'Interaction', (wval-135,290), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.putText(im0,pointing,(wval-190,340),cv2.FONT_HERSHEY_SIMPLEX,2,(255,255,255),2,cv2.LINE_AA)

                    person1 = Person(hand_gesture,body_language_class,pointing)
                    # print(person1.hand_gesture,person1.expression,person1.pointing)
                    cv2.putText(im1, person1.hand_gesture,
                                   (nosexreal+70,nosez-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA
                                        )
                    cv2.putText(im1, person1.pointing,
                                   (nosexreal+70,nosez+10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA
                                        )
                    if(person1.expression=="Sad"):
                        pcolor=(255,0,0)
                    else:
                        pcolor=(0,0,255)
                    cv2.circle(im1,(nosexreal+60,nosez),10,pcolor,-1)
                    cv2.imshow('drawing',im1)
                    im_merge = cv2.hconcat([im0, depth])
                    cv2.imshow('mpYolo', im_merge)
                        # cv2.waitKey(1)  # 1 millisecond

                t2 = time_sync()
                # Print time (inference + NMS)
                print(f'{s}Done. ({t2 - t1:.3f}s)')
                #hrcode_end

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


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
