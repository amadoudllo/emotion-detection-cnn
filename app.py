# ============================================================
# app.py : Serveur Flask — Détection d'émotions en temps réel
# Le modèle est chargé automatiquement depuis Hugging Face
# ============================================================

from flask import Flask, render_template, Response, jsonify
from huggingface_hub import hf_hub_download
import cv2, numpy as np, tensorflow as tf, json

app = Flask(__name__)

# --- Charger le modèle depuis Hugging Face ---
print("⏳ Téléchargement du modèle depuis Hugging Face...")
model_path = hf_hub_download(
    repo_id  = "Amadoudllo/emotion-detection-cnn",
    filename = "best_cnn_model.keras"
)
model = tf.keras.models.load_model(model_path)
print("✅ Modèle chargé !")

# --- Charger le mapping classes ---
with open("class_indices.json", "r") as f:
    idx_to_class = json.load(f)

# --- Détecteur de visages Haar Cascade ---
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# --- Paramètres ---
IMG_SIZE     = 48
current_data = {"emotion": "...", "confidence": 0.0, "all_scores": {}}

# Couleurs par émotion (BGR pour OpenCV)
COLORS = {
    "Angry"    : (0,   0,   255),
    "Fear"     : (255, 0,   255),
    "Happy"    : (0,   255, 255),
    "Neutral"  : (200, 200, 200),
    "Sad"      : (255, 0,   0  ),
    "Surprise" : (0,   165, 255),
}

def clean_label(label):
    """ Corrige la faute de frappe Suprise → Surprise """
    return "Surprise" if label == "Suprise" else label

def process_frame(frame):
    """ Détecte les visages et prédit l'émotion sur chaque frame """
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Préparer le visage pour le modèle
        roi   = cv2.resize(gray[y:y+h, x:x+w], (IMG_SIZE, IMG_SIZE))
        inp   = roi.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.

        # Prédiction
        preds      = model.predict(inp, verbose=0)[0]
        idx        = np.argmax(preds)
        emotion    = clean_label(idx_to_class[str(idx)])
        confidence = preds[idx] * 100

        # Mettre à jour les données globales
        current_data.update({
            "emotion"    : emotion,
            "confidence" : round(float(confidence), 1),
            "all_scores" : {
                clean_label(idx_to_class[str(i)]): round(float(preds[i])*100, 1)
                for i in range(len(preds))
            }
        })

        # Dessiner sur la frame
        color = COLORS.get(emotion, (0, 255, 0))
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        label = f"{emotion} ({confidence:.1f}%)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x, y-th-12), (x+tw+10, y), color, -1)
        cv2.putText(frame, label, (x+5, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame

def generate_frames():
    """ Génère les frames webcam en continu pour le streaming """
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while True:
        ok, frame = cap.read()
        if not ok: break
        _, buf = cv2.imencode(".jpg", process_frame(frame))
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/emotion_data")
def emotion_data():
    return jsonify(current_data)

if __name__ == "__main__":
    print("\n🚀 Application démarrée !")
    print("   👉 http://localhost:5000\n")
    app.run(debug=False, host="0.0.0.0", port=5000)
