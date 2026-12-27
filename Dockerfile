FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends python3-qgis \
    && rm -rf /var/lib/apt/lists/*

COPY vendor/geocongoai-0.5.0-py3-none-any.whl ./vendor/
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY worker ./worker

EXPOSE 8000

CMD ["python", "-m", "worker.main"]
