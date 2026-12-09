# Computer Vision & Real-Time Face Analysis

Deep learning and computer vision pipelines in Python for real-time face analysis, video object detection, and image classification in Dockerized Linux environments.

## Features & Tech Stack
* **Face Analysis:** Face & landmark detection (**RetinaFace**, **OpenCV Haar Cascades**) with real-time age, gender, race, and emotion estimation (**DeepFace**).
* **Object Detection:** Frame-by-frame vehicle detection and counting on video streams (**YOLOv8**, **OpenCV**, `argparse`).
* **Classification:** Transfer learning with **ConvNeXt-Tiny** and a custom two-layer neural network in **PyTorch**.
* **Environment:** Containerized with **Docker** and **Docker Compose**.

## Run
```bash
docker-compose up --build
# or locally:
pip install -r requirements.txt && python yolo_simple.py
