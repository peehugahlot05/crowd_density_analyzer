---
title: Crowd Density Analyzer
emoji: 👥
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.1
app_file: gradio_app.py
pinned: false
license: mit
---

# 👥 Crowd Density Analyzer

> Analyze crowd density in any image using **YOLOv8** for person detection and **CSRNet** for density estimation — with a heatmap overlay and an automatic high-density alert.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00BFA6" alt="YOLOv8" />
  <img src="https://img.shields.io/badge/Gradio-App-F97316?logo=gradio&logoColor=white" alt="Gradio" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License" />
</p>

## 🚀 Live Demo

**Try it on Hugging Face Spaces →** [peehugahlot05/crowd-density-analyzer](https://huggingface.co/spaces/peehugahlot05/crowd-density-analyzer)

---

## 📖 Overview

Crowd Density Analyzer estimates how many people are in a scene and how densely
they are packed. It combines two complementary computer-vision models:

- **YOLOv8** detects and counts individual people (accurate when the crowd is sparse).
- **CSRNet** estimates a continuous density map and total count (robust in dense,
  overlapping crowds where individual detection fails).

The result is a head count, a color-coded density heatmap, and a **Low / Medium /
High** density alert — useful for crowd monitoring, event safety, and public-space
analytics.

## ✨ Features

- 🔍 **Dual-model analysis** — YOLOv8 detection count + CSRNet density count
- 🌡️ **Density heatmap** — JET-colormap overlay highlighting crowded regions
- 🚨 **Automatic alerts** — flags high-density scenes as potential anomalies
- 🖼️ **Simple UI** — upload an image, get results instantly
- ☁️ **Deployable** — runs as a free Gradio app on Hugging Face Spaces (ZeroGPU)

## 🧠 How It Works

```
            ┌─────────────┐      person boxes + count
            │   YOLOv8n   │ ───────────────────────────►
Input ─────►│  detection  │
image       └─────────────┘
   │
   │        ┌─────────────┐      density map ──► heatmap overlay
   └───────►│   CSRNet    │ ───────────────────────────►
            │  (VGG16     │      density.sum() = crowd count
            │  backbone)  │
            └─────────────┘
                                 count ──► Low / Medium / High alert
```

1. Upload an image.
2. **YOLOv8** detects people and returns an annotated image + a person count.
3. **CSRNet** produces a density map; its sum is the estimated crowd count.
4. The density map is rendered as a heatmap and blended over the original image.
5. The estimated count is bucketed into an alert level.

### Alert thresholds

| Estimated count | Level  | Alert                    |
| --------------- | ------ | ------------------------ |
| `< 63`          | Low    | No                       |
| `63 – 142`      | Medium | No                       |
| `≥ 143`         | High   | Yes — anomaly detected   |

## 🛠️ Tech Stack

| Layer      | Tools                                         |
| ---------- | --------------------------------------------- |
| Models     | YOLOv8n (Ultralytics), CSRNet (VGG16 backbone)|
| ML runtime | PyTorch, TorchVision                          |
| Vision     | OpenCV, Pillow, NumPy                         |
| Web UI     | Gradio (hosted) / Flask (original app)        |
| Hosting    | Hugging Face Spaces (ZeroGPU)                 |

## 📂 Project Structure

```
crowd_density_app/
├── gradio_app.py       # Gradio entry point (Hugging Face Space)
├── app.py              # Original Flask web app
├── model.py            # CSRNet model definition
├── requirements.txt    # Python dependencies
├── models/             # CSRNet weights (downloaded at runtime)
├── templates/          # Flask HTML templates
├── static/             # CSS, JS, and output images
└── README.md
```

## 💻 Run Locally

**Prerequisites:** Python 3.10+

```bash
# 1. Clone
git clone https://github.com/peehugahlot05/crowd_density_analyzer.git
cd crowd_density_analyzer

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Run the Gradio app
python gradio_app.py

# 3b. …or run the original Flask app
python app.py
```

Then open the printed local URL (Gradio) or <http://localhost:5000> (Flask).

> **Model weights:** The CSRNet checkpoint (`partBmodel_best.pth`) downloads
> automatically from Google Drive on first run, and `yolov8n.pt` is fetched
> automatically by Ultralytics.

## ☁️ Deployment (Hugging Face Spaces)

This repo is configured to deploy as a **Gradio Space on ZeroGPU** — the YAML
block at the top of this file tells Spaces which SDK and entry file to use.

```bash
git remote add space https://huggingface.co/spaces/<username>/crowd-density-analyzer
git push space main
```

The Space installs `requirements.txt`, downloads the model weights, and serves
`gradio_app.py`. A ZeroGPU GPU is attached only while an image is being analyzed
(via the `@spaces.GPU` decorator).

## 📄 License

Released under the [MIT License](LICENSE).

---

<p align="center">Built with ❤️ using YOLOv8 &amp; CSRNet</p>
