"""Count geometric shapes in images with classical computer vision (no training).

Each image is thresholded against its white background, and every connected
blob of at least ``min_area`` pixels counts as one shape.

Usage:
    python solve.py                         # predict data/test -> solution.csv
    python solve.py --evaluate              # also score on data/train + train_labels.csv
    python solve.py --test-dir path/to/pngs --output path/to/out.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MIN_AREA = 10
THRESHOLD = 240


def count_shapes(img: np.ndarray, min_area: int = MIN_AREA, threshold: int = THRESHOLD) -> int:
    """Count non-background blobs of at least ``min_area`` pixels in a BGR image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]  # label 0 is the background
    return int(np.sum(areas >= min_area))


def find_image(img_dir: Path, img_id: str) -> Path:
    """Find ``img_id`` as either a zero-padded (``0007.png``) or plain (``7.png``) file name."""
    for name in (f"{img_id}.png", f"{int(img_id)}.png"):
        path = img_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No image for id {img_id} in {img_dir}")


def count_dir(img_dir: Path, ids: list[str], **kwargs) -> list[int]:
    counts = []
    for i, img_id in enumerate(ids):
        path = find_image(img_dir, img_id)
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not read image {path}")
        counts.append(count_shapes(img, **kwargs))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ids)}")
    return counts


def read_ids(csv_path: Path) -> pd.DataFrame:
    # Keep ids as strings so zero padding ("0007") survives.
    return pd.read_csv(csv_path, dtype={"id": str})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-dir", type=Path, default=data / "test")
    parser.add_argument("--template", type=Path, default=data / "submit_template.csv",
                        help="CSV whose id column lists the test images")
    parser.add_argument("--train-dir", type=Path, default=data / "train")
    parser.add_argument("--train-labels", type=Path, default=data / "train_labels.csv")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "solution.csv")
    parser.add_argument("--evaluate", action="store_true",
                        help="score the counter on the labeled training images first")
    parser.add_argument("--min-area", type=int, default=MIN_AREA)
    parser.add_argument("--threshold", type=int, default=THRESHOLD)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    params = {"min_area": args.min_area, "threshold": args.threshold}

    if args.evaluate:
        labels = read_ids(args.train_labels)
        print(f"Evaluating on {len(labels)} training images...")
        pred = np.array(count_dir(args.train_dir, labels["id"].tolist(), **params))
        true = labels["counts"].to_numpy()
        print(f"  MAE:         {np.mean(np.abs(pred - true)):.2f}")
        print(f"  Exact match: {np.mean(pred == true):.2%}")

    ids = read_ids(args.template)["id"].tolist()
    print(f"Counting shapes in {len(ids)} test images...")
    solution = pd.DataFrame({"id": ids, "counts": count_dir(args.test_dir, ids, **params)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    solution.to_csv(args.output, index=False)
    c = solution["counts"]
    print(f"Saved to {args.output} (min={c.min()}, max={c.max()}, mean={c.mean():.1f})")


if __name__ == "__main__":
    main()
