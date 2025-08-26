FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .

RUN apt-get update && \
apt-get install -y libgl1-mesa-glx libglib2.0-0 libgtk2.0-dev pkg-config libsm6 && \
rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

COPY yolo_simple.py .
#CMD ["python3", "/app/yolo_simple.py"]
