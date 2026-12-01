"""Preprocess CT-RATE volumes and consolidate four-organ TotalSegmentator masks."""

import argparse
import ast
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .prepare import load_table, relative_volume
from .taxonomy import TOTALSEG_ORGAN_GROUPS


def correct_v1(source, metadata, destination):
    import SimpleITK as sitk

    image = sitk.ReadImage(str(source))
    xy = ast.literal_eval(metadata.XYSpacing)
    directions = ast.literal_eval(metadata.ImageOrientationPatient)
    normal = np.cross(directions[:3], directions[3:]).tolist()
    image.SetDirection(tuple(directions) + tuple(normal))
    image.SetOrigin(ast.literal_eval(metadata.ImagePositionPatient))
    image.SetSpacing((*map(float, xy), float(metadata.ZSpacing)))
    image = image * float(metadata.RescaleSlope) + float(metadata.RescaleIntercept)
    sitk.WriteImage(sitk.Cast(image, sitk.sitkInt16), str(destination))


def grouped_mask(array, layout):
    if not np.isfinite(array).all() or not np.equal(array, array.astype(np.int32)).all():
        raise ValueError("Mask must contain finite integer IDs.")
    if layout == "grouped":
        if not np.isin(array, [0, *TOTALSEG_ORGAN_GROUPS]).all():
            raise ValueError("Grouped masks must use IDs 0 through 4.")
        return array.astype(np.uint8)
    if np.min(array) < 0 or np.max(array) > 117:
        raise ValueError("Expected TotalSegmentator total-task labels 0 through 117.")
    out = np.zeros(array.shape, dtype=np.uint8)
    for label, ids in TOTALSEG_ORGAN_GROUPS.items():
        out[np.isin(array, ids)] = label
    return out


def processed_pair(scan, mask_image, layout):
    if scan.shape != mask_image.shape or not np.allclose(
        scan.affine, mask_image.affine, atol=1e-3, rtol=0
    ):
        raise ValueError("Input image and segmentation must share the same physical grid.")
    image = scan.get_fdata(dtype=np.float32)
    mask = grouped_mask(np.asarray(mask_image.dataobj), layout)
    spacing = np.abs(np.diag(scan.affine)[:3])
    size = (
        int(image.shape[0] * spacing[1]),
        int(image.shape[1] * spacing[0]),
        int(image.shape[2] * spacing[2] / 3.0),
    )
    if min(size) < 1:
        raise ValueError("Unsupported input orientation; check NIfTI header and metadata.")

    def resize(data, mode):
        t = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))[None, None]
        return (
            F.interpolate(
                t, size=size, mode=mode, align_corners=False if mode == "trilinear" else None
            )[0, 0]
            .numpy()
            .T
        )

    image = np.clip((resize(image, "trilinear") + 1150.0) / 1500.0, 0.0, 1.0)
    mask = resize(mask, "nearest").astype(np.uint8)
    occupied = np.nonzero(mask)
    if not len(occupied[0]):
        raise ValueError("No target chest organ present in this mask.")
    margin = np.array([5, 20, 20])
    lo = np.maximum([a.min() for a in occupied] - margin, 0)
    hi = np.minimum([a.max() for a in occupied] + margin, mask.shape)
    crop = tuple(slice(i, j) for i, j in zip(lo, hi))
    pad = np.maximum(np.array([112, 256, 352]) - np.array(mask[crop].shape), 0)
    before = pad // 2
    widths = list(zip(before, pad - before))
    scale = np.array(scan.shape) / size
    resize_affine = np.eye(4)
    resize_affine[:3, :3] = np.diag(scale)
    resize_affine[:3, 3] = (scale - 1.0) * 0.5
    permutation = np.eye(4)[[2, 1, 0, 3]]
    shift = np.eye(4)
    shift[:3, 3] = lo - before
    affine = scan.affine @ resize_affine @ permutation @ shift
    return np.pad(image[crop], widths), np.pad(mask[crop], widths), affine


def process_one(a, scan_path, mask_path, table):
    rel = relative_volume(scan_path.name)
    outputs = [a.root / f"processed_{a.split}_{kind}" / rel for kind in ("images", "masks")]
    if all(path.is_file() for path in outputs):
        return
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.root) as tmp:
        source = scan_path
        if table is not None:
            source = Path(tmp) / "corrected.nii.gz"
            correct_v1(scan_path, table.loc[scan_path.name], source)
        scan = nib.load(source)
        if mask_path is None:
            from totalsegmentator.python_api import totalsegmentator

            mask_image = totalsegmentator(scan, ml=True, task="total")
        else:
            mask_image = nib.load(mask_path)
        image, mask, affine = processed_pair(scan, mask_image, a.mask_layout)
        for array, path in zip((image, mask), outputs):
            temp = Path(tmp) / "output.nii.gz"
            nib.save(nib.Nifti1Image(array, affine), temp)
            temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Corrected HU NIfTI volume/directory or original v1 volume with --v1-metadata",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--mask", type=Path, help="Aligned multilabel NIfTI volume/directory")
    group.add_argument(
        "--segment", action="store_true", help="Generate masks with TotalSegmentator (total task)"
    )
    p.add_argument("--mask-layout", choices=["total", "grouped"], default="total")
    p.add_argument("--v1-metadata", type=Path, help="Metadata CSV for uncorrected CT-RATE v1 scans")
    p.add_argument("--split", choices=["train", "valid"], required=True)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    if a.segment and a.mask_layout != "total":
        p.error("TotalSegmentator outputs 117-class total-task labels (--mask-layout total).")
    table = None
    if a.v1_metadata:
        table = load_table(
            a.v1_metadata,
            [
                "XYSpacing",
                "ZSpacing",
                "RescaleSlope",
                "RescaleIntercept",
                "ImagePositionPatient",
                "ImageOrientationPatient",
            ],
        )
    if a.image.is_dir():
        if a.mask and not a.mask.is_dir():
            p.error("Supply a mask directory when --image is a directory.")
        images = sorted(a.image.rglob("*.nii.gz"))
        if not images:
            p.error("No NIfTI volumes found.")
        for scan_path in images:
            mask_path = a.mask / scan_path.relative_to(a.image) if a.mask else None
            process_one(a, scan_path, mask_path, table)
    else:
        process_one(a, a.image, a.mask, table)


if __name__ == "__main__":
    main()
