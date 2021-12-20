import cv2
import socket
import select;
import threading

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("192.168.11.5",1235))
s.listen(10)
clients = []

def loop_handler(connection, address):
    while True:
        for value in clients:
            msg = connection.recv(4096)
            im1 = cv2.imread("ispace.png")
            person=msg.decode("utf-8")
            coords, hand_gesture, expression,pointing=person.split(',  ')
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
            print(person)


while True:
    im1 = cv2.imread("ispace.png")
    cv2.imshow('drawing',im1)
    cv2.waitKey(1)
    try:
        conn, addr = s.accept()

    except KeyboardInterrupt:
        s.close()
        exit()
        break
    clients.append((conn, addr))
    thread = threading.Thread(target=loop_handler, args=(conn, addr), daemon=True)
    thread.start()
