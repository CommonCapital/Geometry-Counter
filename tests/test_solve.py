import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solve  # noqa: E402


def _canvas(size: int = 200) -> np.ndarray:
    return np.full((size, size, 3), 255, dtype=np.uint8)


def test_blank_image_has_no_shapes():
    assert solve.count_shapes(_canvas()) == 0


def test_counts_separate_shapes():
    img = _canvas()
    cv2.circle(img, (40, 40), 15, (200, 50, 50), -1)
    cv2.rectangle(img, (100, 100), (140, 140), (50, 200, 50), -1)
    triangle = np.array([[150, 20], [190, 20], [170, 60]], dtype=np.int32)
    cv2.fillPoly(img, [triangle], (50, 50, 200))
    assert solve.count_shapes(img) == 3


def test_ignores_specks_smaller_than_min_area():
    img = _canvas()
    cv2.circle(img, (50, 50), 15, (0, 0, 0), -1)
    img[150, 150] = 0  # single-pixel noise
    assert solve.count_shapes(img) == 1


def test_works_on_grayscale_input():
    img = cv2.cvtColor(_canvas(), cv2.COLOR_BGR2GRAY)
    cv2.circle(img, (50, 50), 15, 0, -1)
    assert solve.count_shapes(img) == 1


@pytest.mark.parametrize("file_name", ["0007.png", "7.png"])
def test_find_image_accepts_padded_and_plain_names(tmp_path, file_name):
    (tmp_path / file_name).touch()
    assert solve.find_image(tmp_path, "0007").name == file_name


def test_end_to_end_writes_padded_ids(tmp_path):
    img_dir = tmp_path / "test"
    img_dir.mkdir()
    for i, n in enumerate([1, 2]):
        img = _canvas()
        for k in range(n):
            cv2.circle(img, (30 + 60 * k, 50), 15, (0, 0, 0), -1)
        cv2.imwrite(str(img_dir / f"{i}.png"), img)
    template = tmp_path / "template.csv"
    template.write_text("id,counts\n0000,0\n0001,0\n")
    out = tmp_path / "solution.csv"

    solve.main(["--test-dir", str(img_dir), "--template", str(template), "--output", str(out)])

    assert out.read_text().splitlines() == ["id,counts", "0000,1", "0001,2"]
    assert pd.read_csv(out, dtype={"id": str})["id"].tolist() == ["0000", "0001"]
