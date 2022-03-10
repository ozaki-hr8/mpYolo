# mpYolo
Method of using mediapipe in conjunction with yolov5 on RealSense D435 / Some application for intelligent Space

【ソースファイル詳細】

**物体認識結果の検索、通知**

detect_rst.py　search.py （index.html)

※以下mediapipeの仕様変更に基づくコード修正版(ub付きファイル)

**骨格情報と物体認識の紐付け**

detect_mp.py dataset_mp.py

**2次元での指差し対象物体の推定**

detect_mp_pointing.py dataset_mp.py：物体認識のバウンディングボックスとHandLandmark.INDEX_FINGER_TIP.valueの座標比較による指差し対象の推定

**mpの認識情報の統合及びインスタンス化**

detect_itg.py dataset_mp.py body_language.pkl (detect_itg_ub.py dataset_mp.py body_language_ub2.pkl)：Personクラスの属性値として，hand_gesture(手の上げ下げ)，expression(happy/sad),pointing(指差し対象)を指定，インスタンス化

**深度情報と物体認識の紐付け**

detect_rs.py dataset_rs.py

**3次元でのインタラクション認識**

detect_itg_rs.py dataset_rs.py body_language_ub2.pkl

**深度情報と骨格情報と物体認識の紐付け**

detect_mp_rs.py dataset_rs.py

**2次元での認識情報の環境地図反映**

detect_drawing.py　dataset_mp.py

**3次元での認識情報の環境地図反映**

detect_drawing_rs.py　dataset_rs.py

**環境地図逆ver**

detect_drawing_rs_reverse.py　dataset_rs.py

**mpの認識情報及び物体とのインタラクション認識の検索，通知**

detect_itg_rst_ub.py detect_drawing_rs_rst.py　result_itg.csv search_itg.py

**学習用クライアント・サーバシステム**

server.py clients.py dataset_rs.py

**テスト用**

test.py

**3次元でのインタラクション認識(22/3/11更新なし)**

detect_mp_rs_itr.py

**2次元でのインタラクション認識**

interaction.py datasets_mp2.py

**2次元でのインタラクション認識(全モデル統合版)**

interaction2.py datasets_mp2.py

**Requirements**

conda install pip (sudo apt install python3-pip)

pip install -r requirements.txt

pip3 install mediapipe

pip3 install scikit-learn

pip3 install pyrealsense2

**実行**

python3 server.py --source 0 --save-txt
python3 clients.py --source 0 --save-txt
