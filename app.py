import os
import uuid
import cv2
import pywt
import numpy as np
from PIL import Image
import torch.nn.functional as F
from network.xception import build_model

import torch
import torch.nn as nn
from torchvision import transforms
import timm

from flask import Flask, render_template, request, jsonify, url_for

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["RESULT_FOLDER"] = os.path.join("static", "results")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "model.pth"
IMG_SIZE = 299
class_names = ["fake", "real"]

def extract_prnu_array_from_pil(pil_img):
    img = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    coeffs2 = pywt.dwt2(gray, "haar")
    LL, (LH, HL, HH) = coeffs2
    prnu = LH + HL + HH

    prnu = (prnu - np.mean(prnu)) / (np.std(prnu) + 1e-8)
    prnu = np.clip(prnu, -3, 3)
    prnu = (prnu + 3) / 6.0
    prnu = cv2.resize(prnu, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
    return prnu

def save_prnu_image(prnu_array):
    prnu_img = (prnu_array * 255).clip(0, 255).astype(np.uint8)
    filename = f"prnu_{uuid.uuid4().hex}.png"
    save_path = os.path.join(app.config["RESULT_FOLDER"], filename)
    Image.fromarray(prnu_img).save(save_path)
    return url_for("static", filename=f"results/{filename}")


def save_prnu_marked_image(image_path, prnu_array, fake_prob):
    img = cv2.imread(image_path)
    if img is None:
        return None

    h, w, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    prnu_resized = cv2.resize(prnu_array, (w, h))
    prnu_uint8 = (prnu_resized * 255).clip(0, 255).astype(np.uint8)

    if len(faces) > 0:
        # 選最大張臉
        x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])

        face_prnu = prnu_uint8[y:y+fh, x:x+fw]
        _, _, _, max_loc = cv2.minMaxLoc(face_prnu)

        center_x = x + max_loc[0]
        center_y = y + max_loc[1]

        box_w = int(fw * 0.55)
        box_h = int(fh * 0.55)
    else:
        center_x, center_y = w // 2, h // 2
        box_w = int(w * 0.35)
        box_h = int(h * 0.35)

    x1 = max(center_x - box_w // 2, 0)
    y1 = max(center_y - box_h // 2, 0)
    x2 = min(center_x + box_w // 2, w)
    y2 = min(center_y + box_h // 2, h)

    if fake_prob > 0.7:
        color = (0, 0, 255)
        text = "High PRNU abnormal area"
    elif fake_prob > 0.4:
        color = (0, 165, 255)
        text = "Possible PRNU abnormal area"
    else:
        color = (0, 255, 0)
        text = "No obvious abnormal area"

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)
    cv2.putText(
        img, text, (x1, max(y1 - 15, 30)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
    )

    filename = f"prnu_marked_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join(app.config["RESULT_FOLDER"], filename)
    cv2.imwrite(save_path, img)

    return url_for("static", filename=f"results/{filename}")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

class XceptionBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "xception",
            pretrained=False,
            num_classes=0,
            global_pool="avg"
        )

    def forward(self, x):
        return self.backbone(x)

class PRNUBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )

    def forward(self, x):
        x = self.net(x)
        return x.view(x.size(0), -1)

class DualStreamModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.rgb_branch = XceptionBranch()
        self.prnu_branch = PRNUBranch()
        self.classifier = nn.Sequential(
            nn.Linear(2048 + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, rgb, prnu):
        f_rgb = self.rgb_branch(rgb)
        f_prnu = self.prnu_branch(prnu)
        fused = torch.cat([f_rgb, f_prnu], dim=1)
        return self.classifier(fused)

model = DualStreamModel(num_classes=2).to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    MODEL_READY = True
else:
    MODEL_READY = False
    print("警告：找不到 model.pth，請把訓練好的 model.pth 放到 app.py 同一層。")
VIDEO_CHECKPOINT = "checkpoints_mixed/best_model_mixed.pth"

FRAMES_SAMPLE = 20

VIDEO_TRANSFORM = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    ),
])

video_model = build_model(num_classes=2).to(device)

if os.path.exists(VIDEO_CHECKPOINT):

    ckpt = torch.load(
        VIDEO_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    video_model.load_state_dict(ckpt["model_state_dict"])

    video_model.eval()

    VIDEO_MODEL_READY = True

    print("影片模型載入成功")

else:

    VIDEO_MODEL_READY = False

    print("找不到影片模型 best_model_mixed.pth")
    
class VideoGradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None

        self.model.conv4.register_forward_hook(self.forward_hook)
        self.model.conv4.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output.detach()

    def backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, img_tensor):
        self.model.zero_grad()

        img_tensor = img_tensor.unsqueeze(0).to(device)
        img_tensor.requires_grad_(True)

        output = self.model(img_tensor)
        class_idx = output.argmax(dim=1).item()

        score = output[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)

        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam,
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


video_gradcam = VideoGradCAM(video_model) if VIDEO_MODEL_READY else None

def predict_image(image_path):
    if not MODEL_READY:
        raise FileNotFoundError("找不到 model.pth，請先放入訓練好的模型權重。")

    pil_img = Image.open(image_path).convert("RGB")
    rgb_tensor = transform(pil_img).unsqueeze(0).to(device)

    prnu_array = extract_prnu_array_from_pil(pil_img)
    prnu_tensor = torch.tensor(
        np.expand_dims(prnu_array, axis=0),
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(rgb_tensor, prnu_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        

    fake_prob = float(probs[0])
    real_prob = float(probs[1])
    pred_idx = int(torch.argmax(probs).item())
    pred_label = class_names[pred_idx]
    confidence = max(fake_prob, real_prob) * 100
    prnu_url = save_prnu_image(prnu_array)
    marked_url = save_prnu_marked_image(image_path, prnu_array, fake_prob)

    return {
    "label": pred_label,
    "confidence": round(confidence, 2),
    "fake_prob": round(fake_prob * 100, 2),
    "real_prob": round(real_prob * 100, 2),
    "prnu_url": prnu_url,
    "marked_url": marked_url
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict-image", methods=["POST"])
def predict_image_route():
    if "image" not in request.files:
        return jsonify({"error": "沒有收到圖片檔案"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "沒有選擇檔案"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        return jsonify({"error": "不支援的圖片格式"}), 400

    filename = f"upload_{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    try:
        result = predict_image(save_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
def save_video_heatmap(face_rgb, cam):
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))

    heatmap = cv2.applyColorMap(
        (cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = (0.5 * face_resized + 0.5 * heatmap).astype(np.uint8)
    combined = np.hstack([face_resized, overlay])

    filename = f"video_heatmap_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join(app.config["RESULT_FOLDER"], filename)

    Image.fromarray(combined).save(save_path)

    return url_for("static", filename=f"results/{filename}")

def predict_video_xception(video_path):
    if not VIDEO_MODEL_READY:
        raise FileNotFoundError("找不到影片模型 best_model_mixed.pth")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("無法讀取影片")

    indices = np.linspace(0, total_frames - 1, FRAMES_SAMPLE, dtype=int)
    fake_probs = []
    best_fake_prob = -1
    best_face_rgb = None
    best_tensor = None

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()

        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            pad = int(h * 0.2)
            ih, iw = frame_rgb.shape[:2]

            face_crop = frame_rgb[
                max(0, y-pad):min(ih, y+h+pad),
                max(0, x-pad):min(iw, x+w+pad)
            ]
        else:
            face_crop = frame_rgb

        pil_img = Image.fromarray(face_crop).convert("RGB")
        tensor = VIDEO_TRANSFORM(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = video_model(tensor)
            probs = torch.softmax(output, dim=1)[0]
            
            fake_prob = float(probs[1])
            

        fake_probs.append(fake_prob)
        if fake_prob > best_fake_prob:
            best_fake_prob = fake_prob
            best_face_rgb = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
            best_tensor = VIDEO_TRANSFORM(Image.fromarray(face_crop).convert("RGB"))

    cap.release()

    if len(fake_probs) == 0:
        raise ValueError("沒有成功分析任何影片影格")

    avg_fake = float(np.mean(fake_probs))
    avg_real = 1 - avg_fake

    label = "fake" if avg_fake >= 0.5 else "real"
    confidence = max(avg_fake, avg_real) * 100
    heatmap_url = None

    if video_gradcam is not None and best_tensor is not None and best_face_rgb is not None:
        cam = video_gradcam.generate(best_tensor)
        heatmap_url = save_video_heatmap(best_face_rgb, cam)

    return {
        "label": label,
        "confidence": round(confidence, 2),
        "fake_prob": round(avg_fake * 100, 2),
        "real_prob": round(avg_real * 100, 2),
        "frames_analyzed": len(fake_probs),
        "heatmap_url": heatmap_url
    }


@app.route("/predict-video", methods=["POST"])
def predict_video_route():
    if "video" not in request.files:
        return jsonify({"error": "沒有收到影片檔案"}), 400

    file = request.files["video"]

    if file.filename == "":
        return jsonify({"error": "沒有選擇影片"}), 400

    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in [".mp4", ".mov", ".avi", ".mkv"]:
        return jsonify({"error": "不支援的影片格式"}), 400

    filename = f"video_{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    try:
        result = predict_video_xception(save_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5002)
