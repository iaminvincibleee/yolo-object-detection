# YOLO Object Detection

Runnable image-inference starter using Ultralytics YOLO. It downloads the small `yolo11n.pt` model on first use; no training dataset is bundled.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.detect --image path/to/image.jpg --output-dir runs
```

Predictions are written under `runs/predictions/`. Set `--weights` to a compatible local weights file and `--device cpu` to force CPU inference. A GPU requires compatible host drivers and a matching PyTorch/CUDA installation.

## Training data

`data/dataset.example.yaml` shows the expected Ultralytics dataset layout. Add your own licensed images and annotations locally; do not commit private or sensitive images. Train using the documented `yolo detect train data=... model=...` command from the Ultralytics CLI after preparing the dataset.

## Docker

```bash
docker build -t yolo-object-detection .
docker run --rm -v "$PWD/images:/images" -v "$PWD/runs:/app/runs" \\
  yolo-object-detection --image /images/example.jpg --output-dir /app/runs
```

Model downloads require network access on first run. Verify model and dataset licenses. This demo is not intended for identity recognition, surveillance, or high-impact decisions.
