# ─── Base image ───────────────────────────────────────────────────────────────
FROM python:3.10-slim

# ─── Working directory ────────────────────────────────────────────────────────
WORKDIR /app

# ─── Install dependencies ─────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Copy source code dan model ───────────────────────────────────────────────
COPY app.py .
COPY serving_model_dir/ serving_model_dir/

# ─── Expose port ──────────────────────────────────────────────────────────────
EXPOSE 5000

# ─── Environment variables ────────────────────────────────────────────────────
ENV SERVING_MODEL_DIR=serving_model_dir/mushroom_model
ENV PORT=5000

# ─── Start server menggunakan gunicorn (production-ready) ─────────────────────
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "120", "app:app"]
