# Works on Hugging Face Spaces (Docker SDK, port 7860) and Render (uses $PORT).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.cache/huggingface FASTEMBED_CACHE_PATH=/app/.cache/fastembed
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the models into the image so the first visitor doesn't wait for downloads.
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY . .
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 7860
CMD ["sh", "-c", "streamlit run app.py --server.port ${PORT:-7860} --server.address 0.0.0.0 --server.headless true"]
