import cv2
import socket

while True:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("192.168.101.82", 1235))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s2.connect(("192.168.101.88", 1235))
    s2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    msg = s.recv(1024)
    msg2 = s2.recv(1024)
    person=msg.decode("utf-8")
    person2=msg2.decode("utf-8")
    coords, hand_gesture, expression,pointing=person.split(',  ')
    im1 = cv2.imread("ispace.png")
    coords = coords.replace("(", "")
    coords = coords.replace(")", "")
    nosexreal,nosey,nosez=coords.split(', ')
    nosexreal=int(nosexreal)
    nosez=int(nosez)
    cv2.putText(im1, hand_gesture,(nosexreal+70,nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(im1, pointing,(nosexreal+70,nosez+10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)

    if(expression=="Sad"):
        pcolor=(255,0,0)
    else:
        pcolor=(0,0,255)
    cv2.circle(im1,(nosexreal+60,nosez),10,pcolor,-1)
    cv2.imshow('drawing',im1)
    cv2.waitKey(1)
