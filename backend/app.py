from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np
import io
import os
import uuid
import traceback
import json

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": [
    "https://sem6-mini-project.vercel.app",
    "http://localhost:3000"
]}})

#  Model paths
MODEL_DIR = os.path.join("container", "weights")
MODEL_PATH = os.path.join(MODEL_DIR, "best.pt")

#  Reload model function
def reload_model():
    global model
    print(" Reloading YOLO model...")
    try:
        model = YOLO(MODEL_PATH)
        print(" Model reloaded successfully!")
    except Exception as e:
        print(" Failed to reload model:", str(e))

# Load model initially
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f" Model not found at {MODEL_PATH}. Please upload your YOLO weights.")
reload_model()

# 🔧 Fixed defect estimates
DEFECT_ESTIMATES = {
    "rust": {"cost": 250, "time": 2},
    "dent": {"cost": 800, "time": 5},
    "hole": {"cost": 2000, "time": 10}
}

CLASS_NAME_MAPPING = {
    "rust": "rust", "rusted": "rust", "rust_spot": "rust", "corrosion": "rust",
    "dent": "dent", "dented": "dent", "damage": "dent",
    "hole": "hole", "puncture": "hole", "pierced": "hole"
}

def calculate_estimates(results, img_shape):
    estimates = []
    total_cost, total_time = 0, 0
    img_area = img_shape[0] * img_shape[1]
    boxes = results[0].boxes
    class_names = results[0].names
    print(f"Debug: Found {len(boxes)} detections")
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        original_label = class_names[cls]
        mapped_label = original_label.lower()
        for key, value in CLASS_NAME_MAPPING.items():
            if key in mapped_label:
                mapped_label = value
                break
        box_area = (x2 - x1) * (y2 - y1)
        size_ratio = box_area / img_area
        size = "small" if size_ratio < 0.03 else "medium" if size_ratio < 0.1 else "large"
        if mapped_label in DEFECT_ESTIMATES:
            cost = DEFECT_ESTIMATES[mapped_label]["cost"]
            time = DEFECT_ESTIMATES[mapped_label]["time"]
            total_cost += cost
            total_time += time
            estimates.append({
                "id": i,
                "type": mapped_label,
                "original_type": original_label,
                "size": size,
                "confidence": round(conf * 100, 1),
                "coordinates": [round(x1), round(y1), round(x2), round(y2)],
                "cost": cost,
                "repair_time": time
            })
        else:
            print(f"Warning: '{mapped_label}' not in DEFECT_ESTIMATES")
    return {
        "defects": estimates,
        "total_cost": total_cost,
        "total_time": total_time
    }

@app.route('/')
def home():
    return " Flask YOLO backend is running!"

@app.route('/detect', methods=['POST', 'OPTIONS'])
def detect():
    try:
        if request.method == 'OPTIONS':
            return '', 204
        if 'image' not in request.files:
            return 'No image provided', 400
        file = request.files['image']
        image_bytes = file.read()
        img_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return 'Invalid image', 400
        os.makedirs("temp", exist_ok=True)
        temp_filename = f"temp/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp_filename, img)
        print(f"📷 Image saved as {temp_filename}, running detection...")
        try:
            results = model(temp_filename, device='cpu')
        except Exception as inference_error:
            print(" Inference failed:", str(inference_error))
            traceback.print_exc()
            reload_model()
            return "Model crashed during inference. Reloaded. Please retry.", 500
        estimates = calculate_estimates(results, img.shape)
        os.remove(temp_filename)
        response = {"estimates": estimates}
        return jsonify(response)
    except Exception as e:
        print(" Error during /detect:", str(e))
        traceback.print_exc()
        return f"Internal Server Error: {e}", 500

@app.route('/detect_image', methods=['POST'])
def detect_image():
    try:
        if 'image' not in request.files:
            return 'No image provided', 400
        file = request.files['image']
        image_bytes = file.read()
        img_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return 'Invalid image', 400
        os.makedirs("temp", exist_ok=True)
        temp_filename = f"temp/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp_filename, img)
        print(f"📷 Image saved as {temp_filename}, running detection...")
        try:
            results = model(temp_filename, device='cpu')
        except Exception as inference_error:
            print("⚠️ Inference failed:", str(inference_error))
            traceback.print_exc()
            reload_model()
            return "Model crashed during inference. Reloaded. Please retry.", 500
        output_img = results[0].plot()
        pil_img = Image.fromarray(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG')
        buf.seek(0)
        os.remove(temp_filename)
        return send_file(buf, mimetype='image/jpeg')
    except Exception as e:
        print("❌ Error during /detect_image:", str(e))
        traceback.print_exc()
        return f"Internal Server Error: {e}", 500

#  Optional health check
@app.route('/health')
def health_check():
    try:
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        temp_path = "temp/health_check.jpg"
        cv2.imwrite(temp_path, dummy_img)
        model(temp_path, device='cpu')
        os.remove(temp_path)
        return jsonify({"status": "ok"})
    except:
        return jsonify({"status": "error"}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Server starting on port {port}...")
    app.run(debug=False, host='0.0.0.0', port=port)
