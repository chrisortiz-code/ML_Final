"""
Segments pca_reconstructions.png into individual row images, then
assembles a trimmed version with only the 3 selected rows:
  row 0 — Original
  row 3 — k=100  (midpoint)
  row 5 — k=25   (most compressed)

Output saved to report/outputs/notebook/
  pca_reconstructions_row_0.png  ... (all individual rows)
  pca_reconstructions_trimmed.png    (3-row composite)
"""

from pathlib import Path
import numpy as np
from PIL import Image

SRC      = Path("report/outputs/notebook/pca_reconstructions.png")
OUT_DIR  = Path("report/outputs/notebook")
KEEP     = [1, 4, 6]          # Original, k=100, k=25  (row 0 = title band)
EXPECTED = 7                   # 6 data rows + 1 title band at top


def find_content_regions(arr: np.ndarray, threshold_frac: float = 0.04):
    H = arr.shape[0]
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


if __name__ == "__main__":
    img = Image.open(SRC).convert("RGB")
    arr = np.array(img)

    regions = find_content_regions(arr)
    print(f"Found {len(regions)} rows (expected {EXPECTED})")
    if len(regions) != EXPECTED:
        print("  WARNING: unexpected row count — adjust threshold_frac if needed")

    # Save all individual rows
    for i, (r0, r1) in enumerate(regions):
        out = OUT_DIR / f"pca_reconstructions_row_{i}.png"
        Image.fromarray(arr[r0:r1]).save(out)
        print(f"  saved {out}")

    # Assemble trimmed composite from selected rows
    selected = [arr[r0:r1] for i, (r0, r1) in enumerate(regions) if i in KEEP]
    composite = np.concatenate(selected, axis=0)
    trimmed_path = OUT_DIR / "pca_reconstructions_trimmed.png"
    Image.fromarray(composite).save(trimmed_path)
    print(f"\nTrimmed composite saved -> {trimmed_path}")
    print("Done.")
