"""
Segments K-Means cluster grid PNGs into individual row images.
Each row in the grid corresponds to one cluster (8 clusters total).

Outputs saved to report/outputs/notebook/ alongside the originals,
named e.g. cluster_grid_row_0.png ... cluster_grid_row_7.png
"""

from pathlib import Path
from PIL import Image
import numpy as np

OUT_DIR = Path("report/outputs/notebook")

GRIDS = [
    ("cluster_grid.png",               "cluster_grid"),
    ("kmeans_cluster_grid_fullimg.png", "cluster_grid_fullimg"),
]


def find_content_regions(arr: np.ndarray, threshold_frac: float = 0.04):
    """
    Returns list of (row_start, row_end) for each content band.
    Separator bands = pixel rows whose per-pixel std across all channels
    is below threshold_frac * global_max_std.
    """
    H = arr.shape[0]
    # std across width*channels per horizontal pixel row
    row_std = arr.reshape(H, -1).astype(float).std(axis=1)
    threshold = row_std.max() * threshold_frac
    is_sep = row_std < threshold

    regions = []
    in_content = False
    start = 0
    for i in range(H):
        if not is_sep[i] and not in_content:
            start = i
            in_content = True
        elif is_sep[i] and in_content:
            regions.append((start, i))
            in_content = False
    if in_content:
        regions.append((start, H))

    return regions


def segment(img_path: Path, prefix: str, expected_rows: int = 8):
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)

    regions = find_content_regions(arr)

    if len(regions) != expected_rows:
        print(f"  WARNING: found {len(regions)} regions, expected {expected_rows}. "
              f"Try adjusting threshold_frac.")
    else:
        print(f"  Found {len(regions)} rows — OK")

    for i, (r0, r1) in enumerate(regions):
        crop = Image.fromarray(arr[r0:r1])
        out_path = OUT_DIR / f"{prefix}_row_{i}.png"
        crop.save(out_path)
        print(f"    saved {out_path}  ({r1 - r0}px tall)")


if __name__ == "__main__":
    for filename, prefix in GRIDS:
        img_path = OUT_DIR / filename
        print(f"\n{filename}")
        if not img_path.exists():
            print(f"  NOT FOUND — skipping")
            continue
        segment(img_path, prefix)

    print("\nDone.")
