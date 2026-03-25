"""
CelebA Dataloader — pulls from Kaggle (jessicali9530/celeba-dataset)

Prerequisites
-------------
1. Install: pip install kaggle torch torchvision pillow pandas
2. Place your Kaggle API key at ~/.kaggle/kaggle.json
   (Download from https://www.kaggle.com/settings → "Create New Token")
3. On Linux/Mac: chmod 600 ~/.kaggle/kaggle.json

Dataset structure after download
---------------------------------
<data_dir>/
    img_align_celeba/        ← ~200k face images
    list_attr_celeba.csv     ← 40 binary attributes per image
    list_eval_partition.csv  ← train/val/test split
"""

import os
import zipfile
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ATTR_NAMES = [
    '5_o_Clock_Shadow', 'Arched_Eyebrows', 'Attractive', 'Bags_Under_Eyes',
    'Bald', 'Bangs', 'Big_Lips', 'Big_Nose', 'Black_Hair', 'Blond_Hair',
    'Blurry', 'Brown_Hair', 'Bushy_Eyebrows', 'Chubby', 'Double_Chin',
    'Eyeglasses', 'Goatee', 'Gray_Hair', 'Heavy_Makeup', 'High_Cheekbones',
    'Male', 'Mouth_Slightly_Open', 'Mustache', 'Narrow_Eyes', 'No_Beard',
    'Oval_Face', 'Pale_Skin', 'Pointy_Nose', 'Receding_Hairline',
    'Rosy_Cheeks', 'Sideburns', 'Smiling', 'Straight_Hair', 'Wavy_Hair',
    'Wearing_Earrings', 'Wearing_Hat', 'Wearing_Lipstick', 'Wearing_Necklace',
    'Wearing_Necktie', 'Young',
]

# CelebA official split codes in list_eval_partition.csv
_SPLIT_MAP = {'train': 0, 'valid': 1, 'test': 2, 'all': None}


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------

def _load_kaggle_credentials():
    """
    Returns (username, key) by checking, in order:
      1. KAGGLE_USERNAME + KAGGLE_KEY environment variables
      2. ~/.kaggle/kaggle.json
      3. kaggle.json in the current directory
    Raises RuntimeError with a clear message if nothing is found.
    """
    import json

    username = os.environ.get('KAGGLE_USERNAME')
    key = os.environ.get('KAGGLE_KEY')
    if username and key:
        return username, key

    search_paths = [
        os.path.join(os.path.expanduser('~'), '.kaggle', 'kaggle.json'),
        os.path.join(os.getcwd(), 'kaggle.json'),
    ]
    # Also check if a custom config dir was set
    config_dir = os.environ.get('KAGGLE_CONFIG_DIR')
    if config_dir:
        search_paths.insert(0, os.path.join(config_dir, 'kaggle.json'))

    for path in search_paths:
        if os.path.isfile(path):
            with open(path) as f:
                creds = json.load(f)
            return creds['username'], creds['key']

    raise RuntimeError(
        "Kaggle credentials not found. Do ONE of the following:\n"
        "  A) Set env vars:  KAGGLE_USERNAME=<you>  KAGGLE_KEY=<token>\n"
        "  B) Place kaggle.json at: ~/.kaggle/kaggle.json\n"
        "  C) Set KAGGLE_CONFIG_DIR to the folder containing kaggle.json\n"
        "Get your token at https://www.kaggle.com/settings → 'Create New Token'"
    )


def download_celeba(data_dir: str ="C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data") -> None:
    """
    Downloads and extracts CelebA from Kaggle using the REST API directly
    (no dependency on the kaggle CLI tool being configured).

    Credentials are read via _load_kaggle_credentials() — see that function
    for the three supported ways to supply them.
    """
    import requests

    img_dir = os.path.join(data_dir, 'img_align_celeba')
    attr_csv = os.path.join(data_dir, 'list_attr_celeba.csv')

    if os.path.isdir(img_dir) and os.path.isfile(attr_csv):
        print(f"CelebA already present at '{data_dir}'. Skipping download.")
        return

    username, key = _load_kaggle_credentials()
    os.makedirs(data_dir, exist_ok=True)

    # Kaggle public API endpoint for dataset download
    url = 'https://www.kaggle.com/api/v1/datasets/download/jessicali9530/celeba-dataset'
    print("Downloading CelebA from Kaggle (this may take several minutes ~1.4 GB)...")

    with requests.get(url, auth=(username, key), stream=True) as r:
        r.raise_for_status()
        zip_path = os.path.join(data_dir, 'celeba-dataset.zip')
        total = int(r.headers.get('content-length', 0))
        downloaded = 0
        with open(zip_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:5.1f}%  ({downloaded // 1_000_000} / {total // 1_000_000} MB)", end='', flush=True)
    print()

    # Extract — the zip may contain nested zips
    print("Extracting...")
    _extract_all(zip_path, data_dir)
    os.remove(zip_path)
    print("Download complete.")


def _extract_all(zip_path: str, dest: str) -> None:
    """Recursively extracts zip files (handles nested zips inside the archive)."""
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(dest)
    # Some Kaggle datasets pack nested zips — extract those too
    for fname in os.listdir(dest):
        if fname.endswith('.zip'):
            nested = os.path.join(dest, fname)
            print(f"  Extracting nested {fname}...")
            _extract_all(nested, dest)
            os.remove(nested)


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class CelebADataset(Dataset):
    """
    PyTorch Dataset for CelebA.

    Parameters
    ----------
    data_dir : str
        Root directory that contains img_align_celeba/ and list_attr_celeba.csv.
    split : str
        One of 'train', 'valid', 'test', or 'all'.
    transform : callable, optional
        Torchvision transform applied to each PIL image.
    attr_names : list[str], optional
        Subset of the 40 attributes to return.  Defaults to all 40.
    """

    def __init__(
        self,
        data_dir: str ="C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data",
        split: str = 'train',
        transform=None,
        attr_names: list = None,
    ):
        if split not in _SPLIT_MAP:
            raise ValueError(f"split must be one of {list(_SPLIT_MAP.keys())}, got '{split}'")

        self.img_dir = os.path.join(data_dir, 'img_align_celeba')
        self.transform = transform
        self.attr_names = attr_names if attr_names is not None else ATTR_NAMES

        # ── Load attributes ───────────────────────────────────────────────
        attr_path = os.path.join(data_dir, 'list_attr_celeba.csv')
        if not os.path.isfile(attr_path):
            raise FileNotFoundError(
                f"Attribute file not found at '{attr_path}'. "
                "Run download_celeba() first."
            )

        attr_df = pd.read_csv(attr_path)
        # The CSV has an 'image_id' column + 40 attribute columns with -1/1 values
        # Convert -1 → 0 so attributes are binary {0, 1}
        attr_df[ATTR_NAMES] = (attr_df[ATTR_NAMES] + 1) // 2

        # ── Filter by split ───────────────────────────────────────────────
        split_code = _SPLIT_MAP[split]
        if split_code is not None:
            partition_path = os.path.join(data_dir, 'list_eval_partition.csv')
            if not os.path.isfile(partition_path):
                raise FileNotFoundError(
                    f"Partition file not found at '{partition_path}'. "
                    "Run download_celeba() first."
                )
            part_df = pd.read_csv(partition_path)
            part_df.columns = ['image_id', 'partition']
            keep = part_df.loc[part_df['partition'] == split_code, 'image_id']
            attr_df = attr_df[attr_df['image_id'].isin(keep)].reset_index(drop=True)

        self.filenames = attr_df['image_id'].tolist()
        # shape: (N, len(self.attr_names))
        self.attrs = torch.tensor(
            attr_df[self.attr_names].values, dtype=torch.float32
        )

    # ── PyTorch interface ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        img_path = os.path.join(self.img_dir, self.filenames[idx])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.attrs[idx]

    # ── Convenience ───────────────────────────────────────────────────────

    def attr_prevalence(self) -> pd.Series:
        """Returns the fraction of images where each attribute is positive."""
        return pd.Series(
            self.attrs.mean(dim=0).tolist(),
            index=self.attr_names,
        ).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def get_celeba_loader(
    data_dir: str = "C:\\Users\\Chris\\OneDrive\\Brock\\Y3\\S2\\396\\Project\\celeba_data",
    split: str = 'train',
    img_size: int = 64,
    batch_size: int = 64,
    num_workers: int = 2,
    attr_names: list = None,
    download: bool = True,
) -> DataLoader:
    """
    Returns a DataLoader for CelebA.

    Parameters
    ----------
    data_dir    : root directory for the dataset
    split       : 'train' | 'valid' | 'test' | 'all'
    img_size    : images are resized to (img_size × img_size)
    batch_size  : mini-batch size
    num_workers : DataLoader worker processes (set 0 on Windows if you see errors)
    attr_names  : subset of attributes to load; None = all 40
    download    : if True, download from Kaggle when data_dir is missing

    Returns
    -------
    DataLoader that yields (images, attrs) where
        images : FloatTensor (B, 3, img_size, img_size)  in [0, 1]
        attrs  : FloatTensor (B, n_attrs)                in {0, 1}
    """
    if download:
        download_celeba(data_dir)

    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),   # → [0, 1] float, shape (3, H, W)
    ])

    dataset = CelebADataset(
        data_dir=data_dir,
        split=split,
        transform=transform,
        attr_names=attr_names,
    )

    shuffle = (split == 'train')
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return loader


# ---------------------------------------------------------------------------
# Quick sanity check (run this file directly: python celeba_dataloader.py)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("Loading CelebA train split...")
    loader = get_celeba_loader(split='train', img_size=64, batch_size=8, num_workers=0)
    dataset = loader.dataset

    print(f"  Images      : {len(dataset):,}")
    print(f"  Attributes  : {len(dataset.attr_names)}")
    print(f"  Attr names  : {dataset.attr_names[:5]} ...")

    # Verify attributes are non-zero
    imgs, attrs = next(iter(loader))
    print(f"\nFirst batch:")
    print(f"  imgs.shape  : {imgs.shape}")
    print(f"  attrs.shape : {attrs.shape}")
    print(f"  attrs sample:\n{attrs[:3]}")

    print("\nAttribute prevalence (top 10):")
    print(dataset.attr_prevalence().head(10).to_string())
