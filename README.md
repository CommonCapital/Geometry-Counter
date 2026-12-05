# Geometry Counter

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Count the geometric shapes (circles, squares, triangles) scattered on each image.

## Problem

Each image is a 2048×2048 PNG of a few hundred solid-colored shapes on a white background.
Predict the number of shapes per image.

| File | Description |
|------|-------------|
| `data/train_labels.csv` | True counts for 2,000 training images |
| `data/submit_template.csv` | Ids of the 8,000 test images |
| `data/train/`, `data/test/` | The images themselves (not in git, see [data/README.md](data/README.md)) |
| `solution.csv` | Our predictions (output of `solve.py`) |

## Solution

No machine learning: the background is plain white, so classical computer vision is enough.

1. Convert to grayscale.
2. **Threshold** at 240: anything darker than near-white is foreground.
3. **Connected components** (8-connectivity): each separate blob is one shape.
4. Ignore blobs smaller than **10 pixels** (anti-aliasing specks).

```python
_, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
count = sum(stats[1:, cv2.CC_STAT_AREA] >= 10)
```

## Results

On the 2,000 labeled training images (`python solve.py --evaluate`):

| Metric | Value |
|--------|-------|
| Mean absolute error | 0.80 shapes |
| Exact count | 51.3% of images |

Test predictions range from 99 to 500 shapes per image (mean 299).

**Known limitation:** shapes that touch or overlap merge into one blob, and very light shapes
can fall above the threshold. Both make the count too low.

## Project Structure

```
.
├── data/                 # labels, test ids; put train/ and test/ images here
├── solve.py              # shape counter + evaluation + prediction
├── solution.csv          # predictions for the test images
├── tests/                # pytest suite (uses synthetic images, no data needed)
├── requirements.txt      # runtime dependencies
└── requirements-dev.txt  # + pytest, ruff
```

## How to Run

Requires Python 3.10+.

```bash
git clone <this-repo-url>
cd geometry_counter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the images in data/train/ and data/test/ (see data/README.md), then:
python solve.py
```

Options:

```bash
python solve.py --evaluate                      # also score on the training images
python solve.py --min-area 20 --threshold 230   # try other parameters
python solve.py --test-dir path/to/pngs --output path/to/solution.csv
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Everything in this repository, including the data, is released under the [MIT License](LICENSE).
# Geometry-Counter
