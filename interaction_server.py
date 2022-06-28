import cv2
import socket
import threading


maxclients = 1
numclients = 0
humanState = None

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("192.168.1.32", 1235))
s.listen(maxclients)

def loop_handler(connection, address):
    global humanState
    global address2
    while True:
        msg = connection.recv(4096)
        humanState = msg.decode("utf-8")
        address2 = address[0]
        print(address)

#環境地図に人の状態を反映
def ip():
    ispaceImg = cv2.imread("ispace.png")

    while True:
        # 鼻のランドマークを認識した時に情報反映
        if(humanState == None):
            continue
        ispaceImg = ispaceImg.copy()
        humanState1 = humanState.split('@')[0]  # d
        coords, action = humanState1.split(',  ')
        coords = coords.replace("(", "").replace(")", "")
        nosex, nosey, nosez = coords.split(', ')
        nosex=int(nosex)
        nosez=int(nosez)
        if(address2 == '192.168.1.33'): #hr1からの通信
            cv2.circle(ispaceImg, (nosex+60, nosez), 10, (255, 0, 0), -1)
            cv2.putText(ispaceImg, action, (nosex+70, nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        elif(address2 == '192.168.101.66'):#hr2からの通信
            cv2.circle(ispaceImg, (nosex+395, nosez), 10, (0, 255, 0), -1)
            cv2.putText(ispaceImg, action, (nosex+70, nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            continue
        # #認識補完
        # if((action1=="None")&&(action2!="None)):
        #     action==action2
        # elif((action2=="None")&&(action1!="None)):
        #     action==action1
        # #2つの認識のうち確率が高い方を採用
        # if((action1!="None")&&(action2!="None)):
        #     if(prob1>prob2):
        #         action=action1
        #     else:
        #         action=action2
        # cv2.circle(ispaceImg, (nosex+395, nosez), 10, (0, 255, 0), -1)
        # cv2.putText(ispaceImg, action, (nosex+70, nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow('iSpace', ispaceImg)
        cv2.waitKey(1)

while True:
    try:
        conn, addr = s.accept()
    except KeyboardInterrupt:
        s.close()
        exit()
        break
    thread = threading.Thread(target=loop_handler, args=(conn, addr), daemon=True)
    thread.start()
    numclients += 1
    if(numclients == maxclients):
        break

# if __name__ == "__main__":
ip()
