FROM python:3.11-slim

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# по умолчанию ничего не делаем (контейнер как runtime-раннер)
CMD ["bash", "-lc", "python --version && sleep infinity"]
