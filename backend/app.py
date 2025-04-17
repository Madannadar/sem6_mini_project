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

# ✅ CORS middleware (acts like a true middleware, handles OPTIONS too)
CORS(app, resources={r"/*": {"origins": [
    "https://sem6-mini-project.vercel.app",
    "http://localhost:3000"  # optional for dev
]}})

# ✅ Check and load YOLO model
MODEL_DIR = os.path.join("container", "weights")
MODEL_PATH = os.path.join(MODEL_DIR, "best.pt")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}. Please upload your YOLO weights.")

print("✅ Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully!")

# Defect repair cost and time estimations
DEFECT_ESTIMATES = {
    "rust": {
        "small": {"cost": 200, "time": 2},  # $200, 2 hours
        "medium": {"cost": 500, "time": 4},  # $500, 4 hours
        "large": {"cost": 1200, "time": 8}   # $1200, 8 hours
    },
    "dent": {
        "small": {"cost": 300, "time": 3},   # $300, 3 hours
        "medium": {"cost": 800, "time": 6},  # $800, 6 hours
        "large": {"cost": 1800, "time": 12}  # $1800, 12 hours
    }
}

def estimate_size_from_box(box_area, img_area):
    """Determine defect size based on relative area"""
    ratio = box_area / img_area
    if ratio < 0.03:
        return "small"
    elif ratio < 0.1:
        return "medium"
    else:
        return "large"

def calculate_estimates(results, img_shape):
    """Calculate repair cost and time estimates for each detection"""
    estimates = []
    total_cost = 0
    total_time = 0
    img_area = img_shape[0] * img_shape[1]
    
    # Extract detections from results
    boxes = results[0].boxes
    
    print(f"Debug: Found {len(boxes)} detections") # Debug log
    
    for i, box in enumerate(boxes):
        # Get box coordinates and class
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        label = results[0].names[cls]
        
        print(f"Debug: Detection {i+1} - {label} with confidence {conf}") # Debug log
        
        # Calculate box area and determine size
        box_area = (x2 - x1) * (y2 - y1)
        size = estimate_size_from_box(box_area, img_area)
        
        # Get cost and time estimates
        if label in DEFECT_ESTIMATES:
            cost = DEFECT_ESTIMATES[label][size]["cost"]
            time = DEFECT_ESTIMATES[label][size]["time"]
            total_cost += cost
            total_time += time
            
            estimates.append({
                "id": i,
                "type": label,
                "size": size,
                "confidence": round(conf * 100, 1),
                "coordinates": [round(x1), round(y1), round(x2), round(y2)],
                "cost": cost,
                "repair_time": time
            })
    
    print(f"Debug: Total cost: ${total_cost}, Total time: {total_time} hours") # Debug log
    
    return {
        "defects": estimates,
        "total_cost": total_cost,
        "total_time": total_time
    }
@app.route('/')
def home():
    return "✅ Flask YOLO backend is running!"

@app.route('/detect', methods=['POST', 'OPTIONS'])
def detect():
    try:
        if request.method == 'OPTIONS':
            print("🟡 Preflight request received.")
            return '', 204

        if 'image' not in request.files:
            print("❌ No image file found in the request.")
            return 'No image provided', 400

        file = request.files['image']
        image_bytes = file.read()
        img_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            print("❌ Could not decode image.")
            return 'Invalid image', 400

        # Save temp image for YOLO inference
        os.makedirs("temp", exist_ok=True)
        temp_filename = f"temp/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp_filename, img)

        print(f"📷 Image saved as {temp_filename}, running detection...")
        results = model(temp_filename, device='cpu')
        
        # Calculate cost and time estimates
        estimates = calculate_estimates(results, img.shape)
        
        # Draw detections on image
        output_img = results[0].plot()

        # Convert output to sendable format
        pil_img = Image.fromarray(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG')
        buf.seek(0)

        # Cleanup
        os.remove(temp_filename)
        print("✅ Detection completed, returning image and estimates.")
        
        # Return both the image and estimates as multipart response
        response = {
            "estimates": estimates
        }
        
        # Return JSON with the image URL to be set later
        return jsonify(response)

    except Exception as e:
        print("❌ Error during /detect:", str(e))
        traceback.print_exc()
        return f"Internal Server Error: {e}", 500

@app.route('/detect_image', methods=['POST'])
def detect_image():
    try:
        if 'image' not in request.files:
            print("❌ No image file found in the request.")
            return 'No image provided', 400

        file = request.files['image']
        image_bytes = file.read()
        img_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            print("❌ Could not decode image.")
            return 'Invalid image', 400

        # Save temp image for YOLO inference
        os.makedirs("temp", exist_ok=True)
        temp_filename = f"temp/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp_filename, img)

        print(f"📷 Image saved as {temp_filename}, running detection...")
        results = model(temp_filename, device='cpu')
        output_img = results[0].plot()

        # Convert output to sendable format
        pil_img = Image.fromarray(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG')
        buf.seek(0)

        # Cleanup
        os.remove(temp_filename)
        print("✅ Detection completed, returning image.")
        return send_file(buf, mimetype='image/jpeg')

    except Exception as e:
        print("❌ Error during /detect_image:", str(e))
        traceback.print_exc()
        return f"Internal Server Error: {e}", 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))  # Render or local
    print(f"🚀 Server starting on port {port}...")
    app.run(debug=False, host='0.0.0.0', port=port)