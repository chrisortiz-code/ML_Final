"""
Loads a random CelebA training image, resizes to 64x56 (the size used for
full-image clustering), scales up for display, then draws a bright yellow
thick border + semi-transparent yellow fill over the 30x30 centre-crop
region — showing clearly how much background is excluded.

Output: report/outputs/notebook/center_crop_highlight.png
"""

import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
import torchvision.transforms as T

from celeba_dataloader import CelebADataset, ATTR_NAMES

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = "C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data"
OUT_PATH   = Path("report/outputs/notebook/center_crop_highlight.png")
IMG_W      = 64          # full image width used for clustering
IMG_H      = 56          # full image height used for clustering
CROP_SIZE  = 30          # centre crop used for face-focused clustering
SCALE      = 10          # upscale factor (56 -> 560, 46 -> 460)
BORDER_W   = 5           # yellow border thickness (scaled pixels)
OVERLAY_A  = 85          # opacity of interior yellow fill (0-255)
SEED       = None        # None = random each run; set int to fix

YELLOW     = (255, 220, 0)
# ──────────────────────────────────────────────────────────────────────────────

def main():
    rng = random.Random(SEED)

    transform = T.Compose([
        T.Resize((IMG_H, IMG_W)),
        T.ToTensor(),
    ])
    dataset = CelebADataset(
        data_dir=DATA_DIR, split='train',
        transform=transform, attr_names=ATTR_NAMES,
    )

    idx = rng.randint(0, len(dataset) - 1)
    img_tensor, _ = dataset[idx]
    # (3, H, W) float32 -> (H, W, 3) uint8
    img_np = (img_tensor.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

    # Scale up for legible display
    disp_w = IMG_W * SCALE   # 560
    disp_h = IMG_H * SCALE   # 460
    base = Image.fromarray(img_np).resize((disp_w, disp_h), Image.NEAREST)

    # Centre-crop box in scaled coordinates
    x_off = (IMG_W - CROP_SIZE) // 2   # 13 px in original space
    y_off = (IMG_H - CROP_SIZE) // 2   # 8 px in original space
    x0 = x_off * SCALE
    y0 = y_off * SCALE
    x1 = x0 + CROP_SIZE * SCALE
    y1 = y0 + CROP_SIZE * SCALE

    # --- semi-transparent yellow fill inside crop box ---
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_o  = ImageDraw.Draw(overlay)
    draw_o.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(*YELLOW, OVERLAY_A))

    result = base.convert("RGBA")
    result = Image.alpha_composite(result, overlay)

    # --- thick yellow border around crop box ---
    draw_b = ImageDraw.Draw(result)
    for t in range(BORDER_W):
        draw_b.rectangle(
            [x0 - t, y0 - t, x1 + t, y1 + t],
            outline=(*YELLOW, 255),
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(OUT_PATH)
    print(f"Saved -> {OUT_PATH}  (image index {idx})")


if __name__ == "__main__":
    main()
