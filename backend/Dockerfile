FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
# Set OPENAI_API_KEY and APP_TOKEN at run time; without APP_TOKEN every data route answers 503.
# One process only: the BM25 cache lives in memory. Do not add uvicorn workers.
# Mount a volume at /data, or every upload and the docs index are lost on redeploy.
ENV DATA_DIR=/data PYTHONUNBUFFERED=1
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
