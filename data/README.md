# Data

| Path | Contents | In git? |
|------|----------|---------|
| `train_labels.csv` | `id,counts`: true shape count for each of the 2,000 training images | yes |
| `submit_template.csv` | `id,counts`: the 8,000 test ids (counts all 0) | yes |
| `train/` | 2,000 PNGs, `0000.png` … `1999.png`, 2048×2048 (~134 MB) | no |
| `test/` | 8,000 PNGs, `0.png` … `7999.png`, 2048×2048 (~533 MB) | no |

The image folders are too large to keep in git. Put them here as `data/train/` and `data/test/`,
or point the script at them with `--train-dir` and `--test-dir`.

Ids in the CSVs are zero-padded (`0007`). The script finds an image whether its file is
named `0007.png` or `7.png`.
