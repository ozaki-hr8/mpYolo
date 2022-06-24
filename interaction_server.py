import cv2
import socket
import select;
import threading
from utils.torch_utils import select_device, load_classifier, time_sync
maxclients=1
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("192.168.1.32",1235))
s.listen(maxclients)

person = None
def loop_handler(connection, address):
    global person
    global address2
    while True:
        # t1 = time_sync()
        msg = connection.recv(4096)
        person=msg.decode("utf-8")
        address2=address[0]
        # t2 = time_sync()
        # print(f'{t2 - t1:.3f}s)')
        print(person)

def ip():
    im1 = cv2.imread("ispace.png")
    im1_copy =im1.copy()
    while True:
        if(person==None):
            continue
        
        im1=im1_copy.copy()
        person1=person.split('@')[0]
        coords, action=person1.split(',  ')
        coords = coords.replace("(", "")
        coords = coords.replace(")", "")
        nosexreal,nosey,nosez=coords.split(', ')
        nosexreal=int(nosexreal)
        nosez=int(nosez)
        if(address2=='192.168.1.33'):
            cv2.circle(im1,(nosexreal+60,nosez),10,(255, 0,0),-1)
            cv2.putText(im1, action,(nosexreal+70,nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        elif(address2=='192.168.101.66'):
            cv2.circle(im1,(nosexreal+395,nosez),10,pcolor,-1)
            cv2.putText(im1, hand_gesture,(nosexreal+405,nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(im1, pointing,(nosexreal+405,nosez+10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            continue
        print("ss")
        cv2.imshow('drawing',im1)
        cv2.waitKey(1)

# thread2 = threading.Thread(target=ip,daemon=True)
# thread2.start()
numclients=0
while True:
    try:
        conn, addr = s.accept()
    except KeyboardInterrupt:
        s.close()
        exit()
        break
    thread = threading.Thread(target=loop_handler, args=(conn, addr), daemon=True)
    thread.start()
    numclients+=1
    if(numclients==maxclients):
        break
ip()
# while True:
#     try:
#         conn, addr = s.accept()
#     except KeyboardInterrupt:
#         s.close()
#         exit()
#         break
#     thread = threading.Thread(target=loop_handler, args=(conn, addr), daemon=True)
#     thread.start()
