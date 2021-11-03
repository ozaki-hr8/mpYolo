# mpYolo
Method of using mediapipe in conjunction with yolov5 / Some application for intelligent Space

【ソースファイル詳細】

**物体認識の出力情報を扱える状態にする(検索、通知など)**

detect_rst.py：

・コンソールの出力結果をCSV形式で保存（result.csv）

・CSVのセル1つに結果を表示できるようにモデルのラベルを変更

・特定のものが表示されたら通知する

search.py：runs/detect/*における最新のフォルダの0.mp4に対して検索したい物体が含まれるフレームを表示、指定したフレームから最後までの動画を再生

index.html：(search.pyをhtmlで表示させたい)/(現在)：mp4ファイルを指定して、再生しただけ(mp4をh.264に変換する必要あり)

※以下mediapipeの仕様変更に基づくコード修正版(ub付きファイル)

**骨格情報と物体認識の紐付け**

detect_mp.py dataset_mp.py

**2次元での物体とのインタラクション認識(触れた、持ち出したなど)**

detect_mp_rst.py dataset_mp.py：物体認識のバウンディングボックスとPoseLandmark.RIGHT_INDEX.valueの座標比較によるインタラクション推定

**2次元での手のランドマークの情報に基づく指差し対象の推定**

pointing.py dataset_mp.py：物体認識のバウンディングボックスとHandLandmark.INDEX_FINGER_TIP.valueの座標比較による指差し対象の推定

**以上の認識情報の統合及びインスタンス化**

detect_itg.py dataset_mp.py body_language.pkl (detect_itg_ub.py dataset_mp.py body_language_ub2.pkl)：Personクラスの属性値として，hand_gesture(手の上げ下げ)，expression(happy/sad),pointing(指差し対象)を指定，インスタンス化

**深度情報との紐付け、3次元インタラクション認識**

detect_itg_rs.py dataset_rs.py body_language_ub2.pkl

**人間の認識情報及びを物体とのインタラクション認識の検索**

detect_itg_rst_ub.py　result_itg.csv search_itg.py

**Requirements**

conda install pip (sudo apt install python3-pip)

pip install -r requirements.txt

pip3 install mediapipe

pip3 install scikit-learn

pip3 install pyrealsense2

**実行**

python3 detect_drawing_rs.py --source 0 --save-txt
