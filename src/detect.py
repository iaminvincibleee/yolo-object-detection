"""Run image object detection with an Ultralytics YOLO model."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Input image path")
    parser.add_argument("--weights", default="yolo11n.pt", help="Model weights or supported model name")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default=None, help="Inference device, for example cpu or 0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError("--confidence must be between 0 and 1")

    model = YOLO(args.weights)
    results = model.predict(
        source=str(args.image),
        conf=args.confidence,
        device=args.device,
        project=str(args.output_dir),
        name="predictions",
        exist_ok=True,
        save=True,
    )
    print(f"Processed {len(results)} image(s); annotated output: {args.output_dir / 'predictions'}")


if __name__ == "__main__":
    main()
