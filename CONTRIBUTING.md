# Contributing

Thanks for your interest! Issues and pull requests are welcome.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check .
pytest
```

Both run automatically in CI on every pull request. The tests draw their own synthetic images,
so they don't need the dataset.

## Guidelines

- Keep changes focused: one idea per pull request.
- If you change the counting method, include the output of `python solve.py --evaluate` in the
  PR description and update the results table in `README.md`.
- Don't commit images; `data/train/` and `data/test/` are git-ignored on purpose.

## Ideas

- Split touching or overlapping shapes (distance transform + watershed)
- Detect very light shapes with a color-distance threshold instead of grayscale
- Tune `--min-area` and `--threshold` on the training labels
