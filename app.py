import os
import time
import uuid
import base64
import io
import numpy as np
import tensorflow as tf
import cv2  # <--- Tambahkan ini!
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

app = Flask(__name__)
CORS(app)

# Pastikan folder uploads ada (biar file asli tetep tersimpan)
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load Model
model = tf.keras.models.load_model('model_chili_efficientnetb0.keras')
class_names = ['Bacterial Spot', 'Cercospora Leaf Spot', 'Curl Virus', 
               'Healthy Leaf', 'Nutrition Deficiency', 'White spot']

# Konfigurasi Saran
saran_penyakit = {
    'Bacterial Spot': 'Semprot fungisida tembaga, sanitasi kebun.',
    'Cercospora Leaf Spot': 'Gunakan mankozeb, sirkulasi udara baik.',
    'Curl Virus': 'Kendalikan kutu kebul, cabut tanaman sakit.',
    'Healthy Leaf': 'Kondisi bagus! Jaga nutrisi.',
    'Nutrition Deficiency': 'Beri pupuk NPK/mikro.',
    'White spot': 'Kurangi kelembapan, gunakan fungisida.'
}

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    try:
        file = request.files['file']
        
        # 1. Simpan file asli (Biar gak dihapus, taruh di uploads)
        filename = f"{int(time.time())}_{file.filename}"
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)
        
        # 2. Preprocessing (SAMA PERSIS seperti screenshot suksesmu)
        # load_img melakukan resize ke 224x224
        img_raw = tf.keras.utils.load_img(file_path, target_size=(224, 224))
        img_array = tf.keras.utils.img_to_array(img_raw)
        img_final = np.expand_dims(img_array, axis=0)
        
        # 3. Prediksi
        predictions = model.predict(img_final, verbose=0)
        scores = predictions[0]
        highest_idx = np.argmax(scores)
        highest_score = float(scores[highest_idx] * 100)
        
        # --- KUNCI PERBAIKAN: Konversi Gambar Hasil Scale (224x224) ke Base64 ---
        # img_array isinya data RGB (224, 224, 3) dalam float 0-255.
        # Konversi dulu ke format uint8 (standar gambar)
        img_uint8 = img_array.astype('uint8')
        
        # OpenCV pakai BGR, Keras pakai RGB. Kita balik dulu warnanya.
        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        
        # Encode array gambar menjadi format JPEG di memori
        _, buffer = cv2.imencode('.jpg', img_bgr)
        
        # Ubah buffer JPEG menjadi Base64 string
        encoded_image = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'status': "Valid" if highest_score >= 55.0 else "Low Confidence",
            'image_data': encoded_image, # SEKARANG INI GAMBAR 224x224
            'prediction': {
                'class': class_names[highest_idx],
                'confidence': f"{highest_score:.2f}%",
                'saran': saran_penyakit.get(class_names[highest_idx], 'N/A')
            },
            'analysis_details': {
                'latency_ms': f"{(time.time() - start_time) * 1000:.2f}ms",
                'all_scores': {class_names[i]: f"{float(scores[i]*100):.2f}%" for i in range(len(class_names))}
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False, port=5000)