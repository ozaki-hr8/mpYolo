import cv2
import time
import pandas
import os
import glob


list_of_files = glob.glob('runs/detect/*')
latest_file = max(list_of_files, key=os.path.getctime)
cap = cv2.VideoCapture(f'/Users/haruhiro/mpYolo/{latest_file}/0.mp4')

if cap.isOpened()== False:
    print("File Open Error")

fps = int(cap.get(cv2.CAP_PROP_FPS))

FPS = 1/(fps*1)

csvfile_path='result.csv'
df = pandas.read_csv(filepath_or_buffer=csvfile_path,encoding="cp932")

object = input('検索したい物体名を入力')
print(f'===== {object}が含まれるフレームを検索 =====')
print(df.loc[df['name1']==f'{object}'].index.values)
print(df.loc[df['name2']==f'{object}'].index.values)
print(df.loc[df['name3']==f'{object}'].index.values)
print(df.loc[df['name4']==f'{object}'].index.values)
print(df.loc[df['name5']==f'{object}'].index.values)
print(df.loc[df['name6']==f'{object}'].index.values)
print(df.loc[df['name7']==f'{object}'].index.values)
print(df.loc[df['name8']==f'{object}'].index.values)
print(df.loc[df['name9']==f'{object}'].index.values)
print(df.loc[df['name10']==f'{object}'].index.values)
#値を１つのリストに入れて、昇順で入れ替える
output_frame= input('出力したいフレーム番号を入力')
cap.set(cv2.CAP_PROP_POS_FRAMES,int(output_frame))

while cap.isOpened():
    ret, frame = cap.read()
    if ret == True:
        cv2.imshow("Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(FPS)
    else:
        print("Cap Read Error")
        break

cap.release()
cv2.destroyAllWindows()
