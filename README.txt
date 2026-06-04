Deepfake Flask 整合版（含前端介面）

資料夾結構：
deepfake_flask_project_integrated/
├── app.py
├── model.pth
├── requirements_flask.txt
├── templates/
│   └── index.html
├── static/
│   └── results/
└── uploads/

使用步驟：
1. 進入資料夾
   cd deepfake_flask_project_integrated

2. 安裝套件
   pip install -r requirements_flask.txt

3. 執行 Flask
   python app.py

4. 打開瀏覽器
   http://127.0.0.1:5000

目前功能：
- 照片上傳預覽
- 串接 /predict-image 後端模型
- 顯示 Fake / Real、信心水準、Fake 機率、Real 機率
- 顯示 PRNU 相機指紋殘差圖
- 影片上傳預覽保留，後端目前回傳「尚未支援影片偵測」

注意：
- app.py、model.pth 必須放在同一層。
- 若安裝 timm 或 torch 失敗，請先確認 Python 版本與 PyTorch 安裝環境。
