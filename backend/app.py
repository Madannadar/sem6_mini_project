from flask import Flask, request, send_file
from flask_cors import CORS
from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np
import io
import os
import uuid
import traceback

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
        print("❌ Error during /detect:", str(e))
        traceback.print_exc()
        return f"Internal Server Error: {e}", 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))  # Render or local
    print(f"🚀 Server starting on port {port}...")
    app.run(debug=False, host='0.0.0.0', port=port)
