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

# ✅ CORS middleware
CORS(app, resources={r"/*": {"origins": [
    "https://sem6-mini-project.vercel.app",
    "http://localhost:3000"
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
# Rust: Low cost, Dent: Medium cost, Hole: High cost
DEFECT_ESTIMATES = {
    "rust": {
        "small": {"cost": 150, "time": 1},
        "medium": {"cost": 300, "time": 2},
        "large": {"cost": 600, "time": 4}
    },
    "dent": {
        "small": {"cost": 400, "time": 3},
        "medium": {"cost": 800, "time": 5},
        "large": {"cost": 1500, "time": 8}
    },
    "hole": {
        "small": {"cost": 1000, "time": 5},
        "medium": {"cost": 2000, "time": 10},
        "large": {"cost": 3500, "time": 18}
    }
}

# Map class names from model to our estimation categories
# This handles cases where model output might use different names
CLASS_NAME_MAPPING = {
    "rust": "rust",
    "rusted": "rust",
    "rust_spot": "rust",
    "corrosion": "rust",
    "dent": "dent",
    "dented": "dent",
    "damage": "dent",
    "hole": "hole",
    "puncture": "hole",
    "pierced": "hole"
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
    
    # Debug output
    print(f"Debug: Found {len(boxes)} detections")
    
    # Get class names from model
    class_names = results[0].names
    print(f"Debug: Available class names: {class_names}")
    
    for i, box in enumerate(boxes):
        # Get box coordinates and class
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        
        # Get original label from model
        original_label = class_names[cls]
        
        # Map the model's label to our estimation categories
        # Default to the original label if not found in mapping
        mapped_label = original_label.lower()
        for key, value in CLASS_NAME_MAPPING.items():
            if key in mapped_label:
                mapped_label = value
                break
                
        print(f"Debug: Detection {i+1} - Original: {original_label}, Mapped: {mapped_label}, Confidence: {conf}")
        
        # Calculate box area and determine size
        box_area = (x2 - x1) * (y2 - y1)
        size = estimate_size_from_box(box_area, img_area)
        
        # Check if the mapped label is in our estimates dictionary
        if mapped_label in DEFECT_ESTIMATES:
            cost = DEFECT_ESTIMATES[mapped_label][size]["cost"]
            time = DEFECT_ESTIMATES[mapped_label][size]["time"]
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
            print(f"Warning: Mapped label '{mapped_label}' not found in DEFECT_ESTIMATES")
    
    print(f"Debug: Generated {len(estimates)} estimates")
    print(f"Debug: Total cost: ${total_cost}, Total time: {total_time} hours")
    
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
            return '', 204

        if 'image' not in request.files:
            return 'No image provided', 400

        file = request.files['image']
        image_bytes = file.read()
        img_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            return 'Invalid image', 400

        # Save temp image for YOLO inference
        os.makedirs("temp", exist_ok=True)
        temp_filename = f"temp/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp_filename, img)

        print(f"📷 Image saved as {temp_filename}, running detection...")
        results = model(temp_filename, device='cpu')
        
        # Debug - check what's in the results
        print(f"Detection results: {len(results)} items")
        print(f"First result has {len(results[0].boxes)} boxes")
        
        # Calculate cost and time estimates
        estimates = calculate_estimates(results, img.shape)
        
        # Cleanup
        os.remove(temp_filename)
        
        # Debug - print the final response
        response = {"estimates": estimates}
        print(f"Response data: {json.dumps(response)}")
        
        return jsonify(response)

    except Exception as e:
        print("❌ Error during /detect:", str(e))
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

        # Save temp image for YOLO inference
        os.makedirs("temp", exist_ok=True)
        temp_filename = f"temp/{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp_filename, img)

        print(f"📷 Image saved as {temp_filename}, running detection...")
        results = model(temp_filename, device='cpu')
        
        # Debug - show how many detections
        print(f"Image detection: found {len(results[0].boxes)} boxes")
        
        output_img = results[0].plot()

        # Convert output to sendable format
        pil_img = Image.fromarray(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG')
        buf.seek(0)

        # Cleanup
        os.remove(temp_filename)
        
        return send_file(buf, mimetype='image/jpeg')

    except Exception as e:
        print("❌ Error during /detect_image:", str(e))
        traceback.print_exc()
        return f"Internal Server Error: {e}", 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Server starting on port {port}...")
    app.run(debug=False, host='0.0.0.0', port=port)