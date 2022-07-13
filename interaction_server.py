import cv2
import socket
import threading


maxclients = 2
numclients = 0
humanState = None
# 環境地図における人の座標
emx,emy  = 0 ,0


s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("172.31.141.183", 1235))
s.listen(maxclients)


def loop_handler(connection, address):
    global humanState
    global address2
    while True:
        msg = connection.recv(1000)
        humanState = msg.decode("utf-8")
        address2 = address[0]
        # print(humanState)

# 環境地図に人の状態を反映


def ip():
    # ispaceImg = cv2.imread("ispace.png")
    
    
    while True:
        action1, action2, nosex1, nosex2, nosez1, nosez2, prob1, prob2 = "None", "None", 0, 0, 0, 0, 0, 0
        
        # 鼻のランドマークを認識した時に情報反映
        if(humanState == None):
            continue
        ispaceImg = cv2.imread("ispace_frontier.png")
        # ispaceImg = ispaceImg.copy()
        humanState1 = humanState.split('@')[0]  # d
        print(humanState1)
        coords, action, prob = humanState1.split(',  ')
        coords = coords.replace("(", "").replace(")", "")
        nosex, nosey, nosez = coords.split(', ')
        nosex = int(nosex)
        nosez = int(nosez)
        if(address2 == '172.31.137.48'):  # hr1からの通信
            # cv2.circle(ispaceImg, (nosex+60, nosez), 10, (255, 0, 0), -1)
            # cv2.putText(ispaceImg, action, (nosex+70, nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            action1 = action
            nosex1, nosez1 = nosex, nosez
            prob1 = prob
        elif(address2 == '172.31.131.30'):  # hr2からの通信
            action2 = action
            nosex2, nosez2 = nosex, nosez
            prob2 = prob
            # cv2.circle(ispaceImg, (nosex+395, nosez), 10, (0, 255, 0), -1)
            # cv2.putText(ispaceImg, action, (nosex+405, nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        else:
            continue
        #認識補完
        if((action1 == "None") and (action2 != "None")):
            action = action2
            emx, emy = nosex2, nosez2+16
            prob = prob2
        elif((action2 == "None") and (action1 != "None")):
            action = action1
            emx, emy = nosez1+66, 671-nosex1
            prob = prob1
        # 2つの認識のうち確率が高い方を採用
        elif((action2 == "None") and (action1 == "None")):
            emx,emy =emx,emy
        else:
            if(prob1 > prob2):
                action = action1
                emx, emy = nosez1+66, 671-nosex1
                prob = prob1
            else:
                action = action2
                emx, emy = nosex2, nosez2+16
                prob = prob2
        cv2.circle(ispaceImg, (emx, emy), 10, (0, 255, 0), -1)
        cv2.putText(ispaceImg, action, (emx+10, emy-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow('iSpace', ispaceImg)
        cv2.waitKey(1)


while True:
    try:
        conn, addr = s.accept()
    except KeyboardInterrupt:
        s.close()
        exit()
        break
    thread = threading.Thread(
        target=loop_handler, args=(conn, addr), daemon=True)
    thread.start()
    numclients += 1
    if(numclients == maxclients):
        break

# if __name__ == "__main__":
ip()
