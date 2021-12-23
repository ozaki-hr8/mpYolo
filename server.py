import cv2
import socket
import select;
import threading
from utils.torch_utils import select_device, load_classifier, time_sync
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("192.168.101.60",1235))
s.listen(10)

person = None
def loop_handler(connection, address):
    global person
    global address2
    while True:
        t1 = time_sync()
        msg = connection.recv(4096)
        person=msg.decode("utf-8")
        address2=address[0]
        t2 = time_sync()
        print(f'{t2 - t1:.3f}s)')

def ip():
    while True:

        if(person==None):
            continue
        im1 = cv2.imread("ispace_multi.png")
        coords, hand_gesture, expression,pointing=person.split(',  ')
        coords = coords.replace("(", "")
        coords = coords.replace(")", "")
        nosexreal,nosey,nosez=coords.split(', ')
        nosexreal=int(nosexreal)
        nosez=int(nosez)
        if(expression=="Sad"):
            pcolor=(255,0,0)
        else:
            pcolor=(0,0,255)
        if(address2=='192.168.101.63'):
            cv2.circle(im1,(nosexreal+60,nosez),10,pcolor,-1)
            cv2.putText(im1, hand_gesture,(nosexreal+70,nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(im1, pointing,(nosexreal+70,nosez+10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        elif(address2=='192.168.101.66'):
            cv2.circle(im1,(nosexreal+395,nosez),10,pcolor,-1)
            cv2.putText(im1, hand_gesture,(nosexreal+405,nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(im1, pointing,(nosexreal+405,nosez+10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            continue
        cv2.imshow('drawing',im1)

        cv2.waitKey(1)

thread2 = threading.Thread(target=ip,daemon=True)
thread2.start()
while True:
    try:
        conn, addr = s.accept()
    except KeyboardInterrupt:
        s.close()
        exit()
        break
    thread = threading.Thread(target=loop_handler, args=(conn, addr), daemon=True)
    thread.start()
