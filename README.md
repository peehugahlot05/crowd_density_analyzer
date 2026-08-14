---
title: Crowd Density Analyzer
emoji: 👥
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
app_file: gradio_app.py
thumbnail: https://huggingface.co/spaces/peehugahlot05/crowd-density-analyzer/resolve/main/thumbnail.png
pinned: false
license: mit
---

# Crowd Density Analyzer

A Flask web app that analyzes crowd density in images using **YOLOv8** for
person detection and **CSRNet** for density estimation. It returns a head
count, a density heatmap overlay, and a Low / Medium / High alert level.

## How it works
1. Upload an image.
2. YOLOv8 detects and counts individual people.
3. CSRNet estimates a density map and a total crowd count.
4. A JET-colormap heatmap is overlaid on the original image.
5. An alert fires when the estimated count crosses the high-density threshold.

## Tech stack
Flask · PyTorch · Ultralytics YOLOv8 · CSRNet (VGG16 backbone) · OpenCV

## Running locally
```bash
pip install -r requirements.txt
pip install torch torchvision   # or the CPU wheel index for a smaller install
python app.py
# open http://localhost:5000
```

## Deployment
This repo is deployed on Hugging Face Spaces via the included `Dockerfile`
(Docker SDK, port 7860).
