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
        try:
            #クライアント側から受信する
            msg = connection.recv(4096)
            for value in clients:
                if value[1][0] == address[0] and value[1][1] == address[1] :
                    im1 = cv2.imread("ispace.png")
                    msg = connection.recv(4096)
                    # msg2 = s2.recv(1024)

                    person=msg.decode("utf-8")
                    coords, hand_gesture, expression,pointing=person.split(',  ')
                    coords = coords.replace("(", "")
                    coords = coords.replace(")", "")
                    nosexreal,nosey,nosez=coords.split(', ')
                    nosexreal=int(nosexreal)
                    nosez=int(nosez)

                    # person2=msg2.decode("utf-8")
                    # coords2, hand_gesture2, expression2,pointing2=person2.split(',  ')
                    # coords2 = coords2.replace("(", "")
                    # coords2 = coords2.replace(")", "")
                    # nosexreal2,nosey2,nosez2=coords2.split(', ')
                    # nosexreal2=int(nosexreal2)
                    # nosez2=int(nosez2)


                    # if(msg):
                    print("s")

                    cv2.putText(im1, hand_gesture,(nosexreal+70,nosez-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(im1, pointing,(nosexreal+70,nosez+10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
                    if(expression=="Sad"):
                        pcolor=(255,0,0)
                    else:
                        pcolor=(0,0,255)
                    cv2.circle(im1,(nosexreal+60,nosez),10,pcolor,-1)

                    # elif(msg2):
                    #     print("s2")
                    #
                    #     if(expression2=="Sad"):
                    #         pcolor2=(255,0,0)
                    #     else:
                    #         pcolor2=(0,0,255)
                    #     cv2.putText(im1, hand_gesture2,(nosexreal2+70,nosez2-10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
                    #     cv2.putText(im1, pointing2,(nosexreal2+70,nosez2+10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
                    #     cv2.circle(im1,(nosexreal2+60,nosez2),10,pcolor2,-1)


                cv2.imshow('drawing',im1)
                cv2.waitKey(1)
        except Exception as e:
            print(e);
            break;

while True:
    try:
        # 接続要求を受信
        conn, addr = s.accept()

    except KeyboardInterrupt:
        s.close()
        exit()
        break
    # アドレス確認
    print("[アクセス元アドレス]=>{}".format(addr[0]))
    print("[アクセス元ポート]=>{}".format(addr[1]))
    print("\r\n");
    # 待受中にアクセスしてきたクライアントを追加
    clients.append((conn, addr))
    # スレッド作成
    thread = threading.Thread(target=loop_handler, args=(conn, addr), daemon=True)
    # スレッドスタート
    thread.start()
