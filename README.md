# 🍄 Mushroom Classification — ML Pipeline dengan TFX

Proyek ini membangun **end-to-end Machine Learning Pipeline** menggunakan **TensorFlow Extended (TFX)** untuk mengklasifikasi jamur sebagai **beracun (poisonous)** atau **aman dimakan (edible)** berdasarkan 22 karakteristik fisiknya.

---

## 📁 Struktur Proyek

```
submission/
├── yogidharma-pipeline/         # Artifacts pipeline TFX
├── data/                        # Dataset mushrooms.csv
├── serving_model_dir/           # Model hasil push dari Pusher
├── monitoring/
│   ├── Dockerfile               # Docker image Prometheus
│   ├── prometheus.yml           # Konfigurasi scraping Prometheus
│   └── prometheus.config        # Alerting rules Prometheus
├── app.py                       # Flask API + Prometheus metrics
├── mushroom_transform.py        # TFX Transform module
├── mushroom_trainer.py          # TFX Trainer module
├── notebook.ipynb               # Pipeline TFX end-to-end
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker image Flask API
├── docker-compose.yml           # Orkestrasi lokal (API + Prometheus + Grafana)
├── Procfile                     # Start command untuk Railway/Heroku
└── README.md
```

---

## 🚀 Cara Menjalankan

### 1. Jalankan Pipeline TFX (Notebook)
```bash
jupyter notebook notebook.ipynb
```
Jalankan semua sel dari atas ke bawah untuk menghasilkan model di `serving_model_dir/`.

### 2. Jalankan Lokal dengan Docker Compose
```bash
docker-compose up -d

# Cek status container
docker-compose ps
```

| Service    | URL                        |
|------------|----------------------------|
| Flask API  | http://localhost:5000      |
| Prometheus | http://localhost:9090      |
| Grafana    | http://localhost:3000      |

### 3. Deploy ke Railway (Cloud)
```bash
npm install -g @railway/cli
railway login
railway init
railway up
```

---

## 🔌 API Endpoints

| Method | Endpoint    | Deskripsi                        |
|--------|-------------|----------------------------------|
| GET    | `/`         | Info service                     |
| GET    | `/health`   | Status kesehatan API             |
| POST   | `/predict`  | Prediksi jamur (JSON body)       |
| GET    | `/metrics`  | Prometheus metrics endpoint      |

### Contoh Request `/predict`
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cap-shape": "x", "cap-surface": "s", "cap-color": "n",
    "bruises": "t", "odor": "p", "gill-attachment": "f",
    "gill-spacing": "c", "gill-size": "n", "gill-color": "k",
    "stalk-shape": "e", "stalk-root": "e",
    "stalk-surface-above-ring": "s", "stalk-surface-below-ring": "s",
    "stalk-color-above-ring": "w", "stalk-color-below-ring": "w",
    "veil-type": "p", "veil-color": "w", "ring-number": "o",
    "ring-type": "p", "spore-print-color": "r",
    "population": "s", "habitat": "u"
  }'
```

### Contoh Response
```json
{
  "prediction": "poisonous",
  "probability_poisonous": 0.9823,
  "confidence": 0.9823,
  "latency_ms": 45.21
}
```

---

## 📊 Metrics yang Dipantau Prometheus

| Metric | Tipe | Deskripsi |
|--------|------|-----------|
| `mushroom_predictions_total` | Counter | Total prediksi (label: poisonous/edible) |
| `mushroom_request_latency_seconds` | Histogram | Distribusi latensi request |
| `mushroom_model_loaded` | Gauge | Status model (1=loaded, 0=error) |
| `mushroom_prediction_confidence` | Histogram | Distribusi confidence score |

---

## 🛠️ Tech Stack

- **ML Pipeline**: TensorFlow Extended (TFX)
- **Model**: TensorFlow SavedModel (MLP Binary Classifier)
- **API**: Flask + Gunicorn
- **Monitoring**: Prometheus + Grafana
- **Cloud**: Railway
- **Container**: Docker
