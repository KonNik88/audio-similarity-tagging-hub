# D:\ML\AudioNN\docker\mlflow\Dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Рабочая директория
WORKDIR /mlflow

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir mlflow

# Хранилище под backend (sqlite) и артефакты
RUN mkdir -p /mlflow/artifacts

EXPOSE 5000

# ВАЖНО: exec-form JSON целиком, без "сломанных" переносов
CMD ["mlflow","server", \
     "--host","0.0.0.0", \
     "--port","5000", \
     "--backend-store-uri","sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination","/mlflow/artifacts"]
