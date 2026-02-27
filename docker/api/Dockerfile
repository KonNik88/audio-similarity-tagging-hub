FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# системные мелочи (опционально)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
 && rm -rf /var/lib/apt/lists/*

# зависимости
COPY docker/api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# код + конфиги
COPY src /app/src
COPY configs /app/configs

# важно для python -m src.api.run
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["python", "-m", "src.api.run"]
