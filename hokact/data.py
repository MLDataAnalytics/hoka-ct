"""PyTorch Dataset and DataLoader builder for preprocessed 3D CT volumes and organ masks."""

import json
import math
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .loader import PhysicalBatchLoader
from .spatial import _crop, _finite_image, _organ_validity, _pad_or_crop_center
from .taxonomy import PATHOLOGIES_18

PRE_CROP = (120, 240, 240)
CROP = (96, 192, 192)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.utils.data.get_worker_info().dataset.rng = random.Random(seed)


def loader(dataset, size, train, workers, seed=42):
    plan = dict(num_workers=workers, cpu_chunk_batch=math.gcd(size, 8))
    return PhysicalBatchLoader(dataset, size, train, plan, worker_init_fn=seed_worker, seed=seed)


class VolumeDataset(Dataset):
    def __init__(self, path, training=False, seed=42):
        path = Path(path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["classes"] != list(PATHOLOGIES_18):
            raise ValueError("Unexpected 18-class abnormality order in manifest.")
        self.rows = manifest["rows"]
        self.root = path.parent
        self.training = training
        self.rng = random.Random(seed if training else seed + 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        scan = nib.load(self.root / row["image"])
        seg = nib.load(self.root / row["mask"])
        if scan.shape != seg.shape or not np.allclose(scan.affine, seg.affine, atol=1e-3, rtol=0):
            raise ValueError(f"CT and mask grids differ for {row['volume_name']}")
        image = _finite_image(scan.get_fdata(dtype=np.float32))
        mask = np.asarray(seg.dataobj)
        if not np.isin(mask, [0, 1, 2, 3, 4]).all():
            raise ValueError(f"Invalid organ mask IDs for {row['volume_name']}")
        image = _pad_or_crop_center(image, PRE_CROP, 0.0)
        mask = _pad_or_crop_center(mask, PRE_CROP, 0)
        start = tuple(
            self.rng.randint(0, n - c) if self.training else (n - c) // 2
            for n, c in zip(image.shape, CROP)
        )
        image = _crop(image, start, CROP).copy()
        mask = _crop(mask, start, CROP).astype(np.uint8)
        return dict(
            image=torch.from_numpy(image).unsqueeze(0),
            mask=torch.from_numpy(mask),
            labels=torch.tensor(row["labels"], dtype=torch.float32),
            text=row.get("text", ""),
            organ_texts=row.get("organ_texts", {}),
            accession_root=row["accession_root"],
            volume_name=row["volume_name"],
            organ_valid_mask=_organ_validity(mask),
        )
