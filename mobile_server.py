
from flask import Flask, request, render_template, send_from_directory
import os
import requests
import uuid
from datetime import datetime
import numpy as np
import tensorflow as tf
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER = "Mobile_Images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "Models_MultiSeed/MobileNetV2_100_Seed_123.keras"

BLYNK_AUTH_TOKEN = os.environ.get("BLYNK_AUTH_TOKEN", "")

model = tf.keras.models.load_model(MODEL_PATH)

history = []
total_predictions = 0

HTML = """
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cucumber Leaf Screening</title>

<style>
* {
    box-sizing: border-box;
}

body {
    font-family: Arial, sans-serif;
    background: linear-gradient(135deg, #e8f5e9, #dceee2);
    margin: 0;
    padding: 25px 15px;
    color: #26352b;
}

.container {
    max-width: 650px;
    margin: auto;
    background: white;
    padding: 25px;
    border-radius: 22px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.09);
}

h1 {
    color: #176b3a;
    text-align: center;
    font-size: 28px;
    margin-bottom: 8px;
}

.subtitle {
    text-align: center;
    color: #718078;
    margin-bottom: 25px;
}

.developer {
    text-align: center;
    margin: 25px 0;
    padding: 20px;
    background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
    border: 1px solid #b7dfc1;
    border-radius: 16px;
}

.developer .label {
    color: #55745e;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.developer h2 {
    color: #176b3a;
    font-size: 25px;
    margin: 10px 0;
}

.developer .role {
    color: #55745e;
    font-size: 13px;
}

.about {
    margin: 25px 0;
    padding: 20px;
    background: #f7fbf7;
    border: 1px solid #dcebdd;
    border-radius: 15px;
}

.about h2 {
    color: #176b3a;
    margin-top: 0;
    font-size: 21px;
}

.about p {
    color: #58675d;
    line-height: 1.7;
    font-size: 14px;
}

.info-item {
    padding: 12px 0;
    border-bottom: 1px solid #e3eee4;
    line-height: 1.6;
    font-size: 14px;
}

.info-item:last-child {
    border-bottom: none;
}

.info-item strong {
    color: #176b3a;
}

.upload-section {
    margin-top: 25px;
    padding: 20px;
    background: #f7fbf7;
    border: 1px solid #e0eee2;
    border-radius: 15px;
}

input[type="file"] {
    width: 100%;
    padding: 13px;
    background: #f5faf6;
    border: 1px dashed #81b88f;
    border-radius: 10px;
}

button {
    background: linear-gradient(135deg, #198754, #116b3c);
    color: white;
    border: none;
    padding: 15px;
    width: 100%;
    border-radius: 10px;
    margin-top: 15px;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
    transition: 0.3s;
}

button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 15px #19875444;
}

.stats {
    display: flex;
    justify-content: center;
    margin: 22px 0;
}

.stat-card {
    width: 100%;
    background: #edf7ef;
    border: 1px solid #c8e6c9;
    padding: 18px;
    border-radius: 14px;
    text-align: center;
}

.stat-card h2 {
    color: #176b3a;
    font-size: 28px;
    margin: 5px 0;
}

.stat-card p {
    color: #55745e;
    font-size: 13px;
    margin: 0;
}

.result {
    padding: 22px;
    border-radius: 16px;
    margin-top: 25px;
    text-align: center;
}

.healthy {
    background: #e8f5e9;
    border: 1px solid #a5d6a7;
}

.affected {
    background: #fff0ed;
    border: 1px solid #ffc2b8;
}

.healthy h2 {
    color: #176b3a;
}

.affected h2 {
    color: #c0392b;
}

.result h3 {
    font-size: 21px;
    margin: 12px 0;
}

img {
    width: 100%;
    max-height: 320px;
    object-fit: contain;
    border-radius: 12px;
    margin-top: 12px;
    background: white;
}

.confidence-bar {
    height: 12px;
    background: #dce5dd;
    border-radius: 20px;
    overflow: hidden;
    margin: 12px 0;
}

.confidence-fill {
    height: 100%;
    background: #198754;
    border-radius: 20px;
}

.history-title {
    color: #176b3a;
    margin-top: 30px;
    border-bottom: 2px solid #e4eee5;
    padding-bottom: 10px;
}

.history {
    background: #f7faf7;
    border-left: 4px solid #198754;
    padding: 15px;
    margin: 12px 0;
    border-radius: 9px;
    line-height: 1.7;
}

.history.affected-history {
    border-left-color: #d9534f;
}

.small {
    color: #718078;
    font-size: 13px;
}

.error {
    color: #c0392b;
    background: #fff0ed;
    padding: 12px;
    border-radius: 9px;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #87958a;
    font-size: 12px;
    margin-top: 30px;
}

@media (max-width: 480px) {
    body {
        padding: 12px;
    }

    .container {
        padding: 18px;
    }

    h1 {
        font-size: 23px;
    }
}
</style>
</head>

<body>

<div class="container">

    <h1>🌿 Cucumber Leaf Screening</h1>
    <p class="subtitle">AI-Based Leaf Health Detection System</p>

    <div class="developer">
        <p class="label">Developed by</p>
        <h2>Muhammad Kashif</h2>
        <p class="role">Project Developer</p>
    </div>

    <!-- About Project Section -->
    <div class="about">

        <h2>📘 About Our Project</h2>

        <p>
            This project is designed to screen cucumber leaf images
            using Deep Learning and an IoT-enabled web-based system.
            Users can upload a cucumber leaf image and receive an
            automated health classification.
        </p>

        <div class="info-item">
            <strong>Project Title:</strong><br>
            Design and Evaluation of an IoT-Enabled Cucumber Leaf
            Health Screening System Using Data-Efficient Deep Learning
        </div>

        <div class="info-item">
            <strong>Deep Learning Model:</strong><br>
            MobileNetV2
        </div>

        <div class="info-item">
            <strong>Classification:</strong><br>
            Healthy Leaves / Visibly Affected Leaves
        </div>

        <div class="info-item">
            <strong>Input:</strong><br>
            Cucumber leaf image uploaded from a mobile phone or computer
        </div>

        <div class="info-item">
            <strong>Output:</strong><br>
            Predicted class and confidence score
        </div>

        <div class="info-item">
            <strong>Development Technologies:</strong><br>
            Python, TensorFlow, Flask, MobileNetV2 and HTML/CSS
        </div>

        <div class="info-item">
            <strong>System Purpose:</strong><br>
            To provide an accessible image-based screening tool
            for cucumber leaf health classification.
        </div>

    </div>

    <div class="stats">
        <div class="stat-card">
            <p>TOTAL PREDICTIONS</p>
            <h2>{{ total_predictions }}</h2>
        </div>
    </div>

    <div class="upload-section">
        <h3>Upload Cucumber Leaf Image</h3>

        <form method="POST" enctype="multipart/form-data">
            <input type="file" name="image" accept="image/*" required>
            <button type="submit">🔍 Upload & Predict</button>
        </form>
    </div>

    {% if result %}
    <div class="result {{ result_class }}">

        <h2>{{ result }}</h2>

        <h3>Confidence: {{ confidence }}%</h3>

        <div class="confidence-bar">
            <div class="confidence-fill"
                 style="width: {{ confidence }}%;">
            </div>
        </div>

        <img src="/images/{{ filename }}">

        <p class="small">{{ date }}</p>

    </div>
    {% endif %}

    {% if error %}
    <div class="error">{{ error }}</div>
    {% endif %}

    <h2 class="history-title">📋 Prediction History</h2>

    {% for item in history %}
    <div class="history {% if item.result == 'Visibly Affected' %}affected-history{% endif %}">

        <b>{{ item.result }}</b>

        <br>
        Confidence: {{ item.confidence }}%

        <br>
        <span class="small">{{ item.date }}</span>

    </div>

    {% else %}
    <p class="small">No predictions yet.</p>
    {% endfor %}

    <div class="footer">
        Cucumber Leaf Screening System
        <br>
        Developed by Muhammad Kashif
    </div>

</div>

</body>
</html>
"""


@app.route("/images/<filename>")
def show_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/", methods=["GET", "POST"])
def upload():

    global total_predictions

    result = None
    confidence = None
    filename = None
    date = None
    error = None
    result_class = ""

    if request.method == "POST":

        image = request.files.get("image")

        if image and image.filename:

            filename = str(uuid.uuid4()) + ".jpg"
            path = os.path.join(UPLOAD_FOLDER, filename)

            try:

                img = Image.open(image).convert("RGB")
                img.save(path, "JPEG")

                img = img.resize((224, 224))

                img_array = np.array(img, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)

                prediction = float(
                    model.predict(img_array, verbose=0)[0][0]
                )

                if prediction >= 0.5:

                    result = "Visibly Affected"
                    confidence = prediction * 100
                    result_class = "affected"

                else:

                    result = "Healthy"
                    confidence = (1 - prediction) * 100
                    result_class = "healthy"

                confidence = round(confidence, 2)

                date = datetime.now().strftime(
                    "%d-%m-%Y %I:%M %p"
                )

                total_predictions += 1

                # Blynk event only for Visibly Affected
                if result == "Visibly Affected" and BLYNK_AUTH_TOKEN:

                    try:

                        response = requests.get(
                            "https://blynk.cloud/external/api/logEvent",
                            params={
                                "token": BLYNK_AUTH_TOKEN,
                                "code": "leaf_affected",
                                "description": "Cucumber leaf is visibly affected"
                            },
                            timeout=10
                        )

                        response.raise_for_status()

                    except requests.RequestException as e:
                        print("Blynk notification failed:", e)

                history.insert(0, {
                    "result": result,
                    "confidence": confidence,
                    "date": date
                })

                del history[10:]

            except Exception as e:

                error = str(e)

    return render_template(
        "index.html",
        result=result,
        result_class=result_class,
        confidence=confidence,
        filename=filename,
        date=date,
        history=history,
        total_predictions=total_predictions,
        error=error
    )


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
