"""
Gradio entry point for Hugging Face Spaces (free ZeroGPU hardware).

This reuses the same YOLOv8 + CSRNet inference logic as the Flask app (app.py),
but exposes it through a Gradio UI. On ZeroGPU the GPU is only attached inside
functions decorated with @spaces.GPU, so models are loaded on CPU at startup and
moved to CUDA inside the decorated `analyze` function.
"""

import os
import cv2
import numpy as np
import torch
import spaces
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from model import CSRNet

# ---------------------------------------------------
# Workaround for a gradio_client schema-parsing bug:
#   "TypeError: argument of type 'bool' is not iterable"
# It crashes when a JSON schema's `additionalProperties` is a bool while
# Gradio builds its API info. See gradio-app/gradio issue #11084.
# ---------------------------------------------------
import gradio_client.utils as _gcu

_orig_json_schema_to_python_type = _gcu._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gcu._json_schema_to_python_type = _safe_json_schema_to_python_type

# ---------------------------------------------------
# Model files
# ---------------------------------------------------
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "partBmodel_best.pth")
os.makedirs(MODEL_DIR, exist_ok=True)

# Download CSRNet weights if not bundled with the Space
if not os.path.exists(MODEL_PATH):
    import gdown
    print("Downloading CSRNet model from Google Drive...")
    url = "https://drive.google.com/uc?id=1toFG5ZxJfzPox5ITR_ga2LxUL_fQZyb9"
    gdown.download(url, MODEL_PATH, quiet=False)

# ---------------------------------------------------
# Load models on CPU at startup.
# ---------------------------------------------------
yolo_model = YOLO("yolov8n.pt")

csrnet_model = CSRNet()
# weights_only=False: this is our own trusted checkpoint, and torch >= 2.6
# defaults to weights_only=True which can fail to load a full checkpoint dict.
checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
csrnet_model.load_state_dict(state_dict)
csrnet_model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------
# Inference helpers (same math as app.py)
# ---------------------------------------------------
def predict_density(image, device):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        density_map = csrnet_model(img_tensor)
    density_map = density_map.squeeze().cpu().numpy()
    count = round(float(density_map.sum()), 2)
    return density_map, count


def generate_heatmap(density_map, original_shape):
    heatmap_resized = cv2.resize(density_map, (original_shape[1], original_shape[0]))
    heatmap_normalized = (heatmap_resized / heatmap_resized.max() * 255).astype(np.uint8)
    return cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)


# ---------------------------------------------------
# Main analyze function. @spaces.GPU attaches a GPU only while this runs.
# Returns results AND toggles the input/results views (see wiring below).
# ---------------------------------------------------
@spaces.GPU
def analyze(image):
    if image is None:
        raise gr.Error("Please upload or select an image first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    csrnet_model.to(device)

    pil_img = image.convert("RGB")
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # ---- YOLO detection ----
    results = yolo_model(img_bgr, device=device)[0]
    persons = [b for b, c in zip(results.boxes.xyxy, results.boxes.cls) if int(c) == 0]
    yolo_count = len(persons)
    yolo_out = cv2.cvtColor(results.plot(), cv2.COLOR_BGR2RGB)

    # ---- CSRNet density ----
    density_map, csrnet_count = predict_density(pil_img, device)
    heatmap = generate_heatmap(density_map, img_bgr.shape)
    heat_overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)
    heat_out = cv2.cvtColor(heat_overlay, cv2.COLOR_BGR2RGB)

    # ---- Alert logic ----
    if csrnet_count < 63:
        level, alert = "Low", "No"
    elif csrnet_count < 143:
        level, alert = "Medium", "No"
    else:
        level, alert = "High", "Yes — anomaly detected"

    color = {"Low": "#16a34a", "Medium": "#d97706", "High": "#dc2626"}[level]
    icon = "🚨" if level == "High" else "✅"
    banner = f"""
    <div style="text-align:center;padding:10px 0 2px;">
      <div style="font-size:1.7rem;font-weight:800;">
        {icon} Level: <span style="color:{color};">{level}</span>
      </div>
      <div style="font-size:1.05rem;margin-top:4px;opacity:.9;">
        Alert: <span style="color:{color};font-weight:700;">{alert}</span>
      </div>
    </div>
    """
    return (
        banner,
        gr.update(value=img_rgb, label="Original Image"),
        gr.update(value=yolo_out, label=f"YOLO Detection ({yolo_count})"),
        gr.update(value=heat_out, label=f"CSRNet Heatmap ({csrnet_count})"),
        gr.update(visible=False),  # hide the input view
        gr.update(visible=True),   # show the results view
    )


# ---------------------------------------------------
# Gradio UI
# ---------------------------------------------------
import gradio as gr

SAMPLES = [
    "examples/sample1.jpg",
    "examples/sample2.jpg",
    "examples/sample3.jpg",
    "examples/sample4.jpg",
]

CSS = """
.gradio-container {max-width: 1120px !important;}
#app-header {
  background: linear-gradient(90deg, #6366f1, #818cf8);
  color: #fff; padding: 20px 26px; border-radius: 16px; margin-bottom: 6px;
}
#app-header h1 {margin: 0; font-size: 1.65rem; font-weight: 800;
  color: #ffffff !important; text-shadow: 0 1px 3px rgba(0,0,0,.30);}
#app-header p {margin: .4rem 0 0; font-size: .95rem;
  color: #ffffff !important; opacity: .95; text-shadow: 0 1px 2px rgba(0,0,0,.22);}
#result-imgs img {border-radius: 12px;}
.result-caption {text-align: center; opacity: .7; font-size: 13px; margin-top: 2px;}
@media (max-width: 700px) {
  #result-imgs {flex-direction: column;}
}
"""


def reset_view():
    """Return to the input view and clear the previous result."""
    return (
        gr.update(visible=True),   # input_view
        gr.update(visible=False),  # results_view
        None,                      # inp (clear upload)
        "",                        # banner
        None, None, None,          # orig / yolo / heat images
    )


with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="indigo"),
    css=CSS,
    title="Crowd Density Analyzer",
) as demo:
    gr.HTML(
        """
        <div id="app-header">
          <h1>👥 Crowd Density Analyzer</h1>
        </div>
        """
    )

    # ---------------- INPUT VIEW ----------------
    with gr.Group(visible=True) as input_view:
        inp = gr.Image(type="pil", label="Upload a crowd image", height=360)
        btn = gr.Button("🔍 Analyze", variant="primary", size="lg")

        gr.Examples(
            examples=SAMPLES,
            inputs=inp,
            label="Or try a sample image",
            examples_per_page=4,
        )

        with gr.Accordion("ℹ️  About this project", open=False):
            gr.HTML(
                """
                <div style="line-height:1.6;">
                  <p>The <strong>Crowd Density Analyzer</strong> is a smart application built
                  using computer vision and deep learning to help monitor and manage crowd
                  density in public spaces. It is ideal for use in:</p>
                  <ul style="margin:8px 0 14px 20px;">
                    <li>Events &amp; Gatherings</li>
                    <li>Public Transport Stations</li>
                    <li>Shopping Malls</li>
                    <li>Disaster Management Zones</li>
                  </ul>
                  <p>It uses <strong>YOLOv8</strong> for real-time person detection and
                  <strong>CSRNet</strong> for crowd density estimation. The models complement
                  each other, YOLO detects and counts visible people, while CSRNet estimates
                  total density, including occluded or partially visible individuals.</p>
                  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
                              gap:14px;margin-top:16px;">
                    <div style="padding:18px;border-radius:14px;background:rgba(99,102,241,.10);text-align:center;">
                      <div style="font-size:26px;">⚡</div>
                      <div style="font-weight:700;margin:6px 0 4px;">Real-Time Alerts</div>
                      <div style="opacity:.8;font-size:14px;">Immediate alerts for high-density zones</div>
                    </div>
                    <div style="padding:18px;border-radius:14px;background:rgba(99,102,241,.10);text-align:center;">
                      <div style="font-size:26px;">👁️</div>
                      <div style="font-weight:700;margin:6px 0 4px;">Accurate Detection</div>
                      <div style="opacity:.8;font-size:14px;">Combines YOLO &amp; CSRNet for robust counting</div>
                    </div>
                    <div style="padding:18px;border-radius:14px;background:rgba(99,102,241,.10);text-align:center;">
                      <div style="font-size:26px;">☁️</div>
                      <div style="font-weight:700;margin:6px 0 4px;">Simple Interface</div>
                      <div style="opacity:.8;font-size:14px;">Upload an image &amp; get results instantly</div>
                    </div>
                  </div>
                </div>
                """
            )

        with gr.Accordion("📖  How it works & FAQ", open=False):
            gr.HTML(
                """
                <div style="line-height:1.6;">
                  <p>This app uses two deep learning models to detect and estimate crowd levels
                  from images:</p>
                  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
                              gap:14px;margin:12px 0 18px;">
                    <div style="padding:18px;border-radius:14px;background:rgba(99,102,241,.10);text-align:center;">
                      <div style="font-size:26px;">🚶</div>
                      <div style="font-weight:700;margin:6px 0 4px;">YOLOv8</div>
                      <div style="opacity:.85;font-size:14px;">Detects people using bounding boxes.
                      Fast, real-time object detection.</div>
                    </div>
                    <div style="padding:18px;border-radius:14px;background:rgba(99,102,241,.14);text-align:center;">
                      <div style="font-size:26px;">🔥</div>
                      <div style="font-weight:700;margin:6px 0 4px;">CSRNet</div>
                      <div style="opacity:.85;font-size:14px;">Generates density maps to estimate crowd
                      count, even when individuals aren't clearly visible.</div>
                    </div>
                  </div>
                  <h4 style="margin:14px 0 6px;">Steps to use</h4>
                  <ol style="margin:0 0 14px 20px;">
                    <li>Upload an image of a crowd scene (or pick a sample).</li>
                    <li>Click <strong>Analyze</strong> to run YOLO and CSRNet.</li>
                    <li>View the bounding boxes, density heatmap, and the alert level.</li>
                  </ol>
                  <h4 style="margin:14px 0 6px;">Technology stack</h4>
                  <ul style="margin:0 0 14px 20px;">
                    <li><strong>Interface:</strong> Gradio</li>
                    <li><strong>Backend:</strong> Python</li>
                    <li><strong>Models:</strong> YOLOv8 (Ultralytics), CSRNet (PyTorch)</li>
                    <li><strong>Deployment:</strong> Hugging Face Spaces (ZeroGPU)</li>
                  </ul>
                  <h4 style="margin:14px 0 6px;">Frequently asked questions</h4>
                  <p style="margin:6px 0;"><strong>📸 What image formats are supported?</strong><br>
                  Common formats like JPG, JPEG, and PNG.</p>
                  <p style="margin:6px 0;"><strong>⏱️ How long does processing take?</strong><br>
                  Typically 2–5 seconds, depending on image size and whether the GPU is warm.</p>
                  <p style="margin:6px 0;"><strong>🧠 How accurate is the crowd count?</strong><br>
                  YOLO detects visible people; CSRNet estimates density in crowded, occluded
                  scenes. Together they give high accuracy.</p>
                  <p style="margin:6px 0;"><strong>🚨 When is an alert triggered?</strong><br>
                  When CSRNet's estimated count crosses the high threshold (≈143).</p>
                </div>
                """
            )

    # ---------------- RESULTS VIEW ----------------
    with gr.Column(visible=False) as results_view:
        banner = gr.HTML()
        with gr.Row(elem_id="result-imgs"):
            with gr.Column():
                orig_img = gr.Image(label="Original Image", height=300)
                gr.HTML("<div class='result-caption'>The image you submitted</div>")
            with gr.Column():
                yolo_out = gr.Image(label="YOLO Detection", height=300)
                gr.HTML("<div class='result-caption'>People detected with bounding boxes</div>")
            with gr.Column():
                heat_out = gr.Image(label="CSRNet Heatmap", height=300)
                gr.HTML("<div class='result-caption'>Crowd density heatmap overlay</div>")
        again_btn = gr.Button("← Analyze another", variant="secondary")

    # ---------------- WIRING ----------------
    btn.click(
        analyze,
        inputs=inp,
        outputs=[banner, orig_img, yolo_out, heat_out, input_view, results_view],
    )
    again_btn.click(
        reset_view,
        outputs=[input_view, results_view, inp, banner, orig_img, yolo_out, heat_out],
    )

if __name__ == "__main__":
    # Let HF Spaces manage SSR (default on). Disabling it leaves the Space's
    # SSR-coordinated frontend unable to hydrate ("Loading..." forever). The
    # harmless 405 SvelteKit lines in the logs are just health-probe noise.
    demo.launch(favicon_path="favicon.png")
