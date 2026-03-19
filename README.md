# 🎭 Emotion Detection CNN

Modèle de Deep Learning pour détecter les émotions faciales en temps réel.

## 📊 Résultats
| Modèle | Test Accuracy |
|--------|--------------|
| CNN from Scratch | **64.44%** 🏆 |
| VGG16 Transfer Learning | 41.86% |
| VGG16 Fine-tuné | 42.04% |

## 😀 Émotions détectées (6 classes)
😠 Angry · 😨 Fear · 😄 Happy · 😐 Neutral · 😢 Sad · 😲 Surprise

## 🛠️ Stack technique
- Python 3.x · TensorFlow/Keras · OpenCV · Flask · Docker

## 🚀 Lancer avec Docker (recommandé)
```bash
# Construire l'image
docker build -t emotion-detection .

# Lancer le container
docker run -p 5000:5000 --device=/dev/video0 emotion-detection
```
Ouvre ensuite : **http://localhost:5000**

## 🚀 Lancer sans Docker
```bash
pip install -r requirements.txt
python app.py
```

## 🤗 Modèle pré-entraîné
Le modèle est disponible sur Hugging Face :
👉 https://huggingface.co/Amadoudllo/emotion-detection-cnn

## 📁 Structure du projet
```
emotion-detection-cnn/
├── app.py                  # Serveur Flask
├── Dockerfile              # Configuration Docker
├── docker-compose.yml      # Docker Compose
├── requirements.txt        # Dépendances Python
├── class_indices.json      # Mapping des classes
└── templates/
      └── index.html        # Interface web
```
