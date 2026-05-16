import os
import time
import tensorflow as tf
from flask import Flask, request, jsonify, Response
from prometheus_client import (
    Counter, Histogram, Gauge,
    generate_latest, CONTENT_TYPE_LATEST
)

app = Flask(__name__)

# ─── Prometheus Metrics ───────────────────────────────────────────────────────
PREDICTION_COUNTER = Counter(
    'mushroom_predictions_total',
    'Total number of predictions',
    ['result']
)
REQUEST_LATENCY = Histogram(
    'mushroom_request_latency_seconds',
    'Prediction request latency in seconds',
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)
MODEL_LOADED = Gauge(
    'mushroom_model_loaded',
    '1 if model is successfully loaded, 0 otherwise'
)
PREDICTION_CONFIDENCE = Histogram(
    'mushroom_prediction_confidence',
    'Confidence score distribution',
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

# ─── Load Model ───────────────────────────────────────────────────────────────
SERVING_MODEL_DIR = os.environ.get(
    'SERVING_MODEL_DIR',
    'serving_model_dir/mushroom_model'
)

# FIX: gunakan variabel Python biasa, bukan akses internal Prometheus
model_is_loaded = False

try:
    versions = sorted(os.listdir(SERVING_MODEL_DIR))
    model_path = os.path.join(SERVING_MODEL_DIR, versions[-1])
    loaded = tf.saved_model.load(model_path)
    infer = loaded.signatures['serving_default']
    MODEL_LOADED.set(1)
    model_is_loaded = True
    print(f"✅ Model loaded from: {model_path}")
except Exception as e:
    infer = None
    MODEL_LOADED.set(0)
    model_is_loaded = False
    print(f"⚠️  Model not loaded: {e}")

# ─── Helper: serialize input sebagai tf.train.Example ────────────────────────
def make_example(feature_dict: dict) -> bytes:
    """
    Konversi dict {feature_name: string_value} → serialized tf.train.Example.
    Sesuai dengan serving signature yang dihasilkan mushroom_trainer.py.
    """
    feature = {}
    for key, value in feature_dict.items():
        feature[key] = tf.train.Feature(
            bytes_list=tf.train.BytesList(value=[str(value).encode()])
        )
    example = tf.train.Example(
        features=tf.train.Features(feature=feature)
    )
    return example.SerializeToString()

# ─── Feature keys yang valid ──────────────────────────────────────────────────
FEATURE_KEYS = [
    "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color",
    "ring-number", "ring-type", "spore-print-color",
    "population", "habitat"
]

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "service": "Mushroom Classification API",
        "model_loaded": model_is_loaded,  # FIX: pakai variabel Python biasa
        "endpoints": {
            "POST /predict": "Predict poisonous/edible",
            "GET  /health":  "Health check",
            "GET  /metrics": "Prometheus metrics"
        }
    })


@app.route('/health', methods=['GET'])
def health():
    status = "ok" if model_is_loaded else "model_not_loaded"  # FIX: pakai variabel Python biasa
    return jsonify({"status": status}), 200


@app.route('/predict', methods=['POST'])
def predict():
    start = time.time()

    if infer is None:
        return jsonify({"error": "Model not loaded"}), 503

    # FIX: tambah pengecekan Content-Type yang lebih robust
    body = request.get_json(force=True, silent=True)
    if body is None:
        return jsonify({"error": "Request body harus berupa JSON yang valid"}), 400

    # Validasi: pastikan semua fitur ada
    missing = [k for k in FEATURE_KEYS if k not in body]
    if missing:
        return jsonify({"error": f"Missing features: {missing}"}), 400

    try:
        # Serialize ke tf.train.Example (sesuai serving signature)
        serialized = make_example(body)
        output = infer(examples=tf.constant([serialized]))

        output_key = list(output.keys())[0]
        prob = float(output[output_key].numpy()[0][0])

        label = "poisonous" if prob >= 0.5 else "edible"
        confidence = prob if label == "poisonous" else 1 - prob

        # Prometheus metrics
        PREDICTION_COUNTER.labels(result=label).inc()
        PREDICTION_CONFIDENCE.observe(confidence)

        latency = time.time() - start
        REQUEST_LATENCY.observe(latency)

        return jsonify({
            "prediction": label,
            "probability_poisonous": round(prob, 4),
            "confidence": round(confidence, 4),
            "latency_ms": round(latency * 1000, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/metrics', methods=['GET'])
def metrics():
    # FIX: gunakan Response object agar bytes content type ter-handle dengan benar
    return Response(
        generate_latest(),
        status=200,
        mimetype=CONTENT_TYPE_LATEST
    )


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
