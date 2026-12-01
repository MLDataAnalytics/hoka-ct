"""Assemble CT-RATE training and validation manifests from volumes, masks, reports, and organ fields."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .taxonomy import ORGAN_NORMAL_TEMPLATES, ORGAN_PATHOLOGIES, ORGANS, PATHOLOGIES_18
from .text import combine_report, sanitize_text, volume_name_to_accession_root

REFERENCE_COUNTS = {"train": 46083, "valid": 2895}


def save_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def hierarchy_records(path):
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = record["study_id"]
            if not key or key in records or record.get("split", "train") != "train":
                raise ValueError(f"Invalid or duplicate train hierarchy key: {key}")
            if not set(ORGANS) <= record["organs"].keys():
                raise ValueError(f"Missing organ annotation: {key}")
            for organ in ORGANS:
                fields = record["organs"][organ]
                if not {"loc", "attr_severity", "concept", "abn"} <= fields.keys():
                    raise ValueError(f"Incomplete four-field hierarchy record: {key}/{organ}")
            records[key] = record
    return records


def load_table(path, required):
    df = pd.read_csv(path)
    if not set(["VolumeName", *required]) <= set(df.columns) or df.VolumeName.duplicated().any():
        raise ValueError(f"Missing columns or duplicate VolumeName in {path}")
    return df.set_index("VolumeName")


def relative_volume(name):
    parts = name.split("_")
    if Path(name).name != name or len(parts) != 4 or not name.endswith(".nii.gz"):
        raise ValueError(f"Unexpected CT-RATE volume name: {name}")
    return Path("_".join(parts[:2])) / "_".join(parts[:3]) / name


def prepare(args):
    root, out = args.root.resolve(), args.out.resolve()
    reference = None
    if isinstance(args.reference_cohort, Path):
        reference = json.loads(args.reference_cohort.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    training = args.split != "valid"
    fragments = []
    records = {}
    if training:
        if not args.hierarchy:
            raise ValueError("Training manifest preparation requires --hierarchy.")
        records = hierarchy_records(args.hierarchy)
        for name in ("desc_info.json", "conc_info.json"):
            fragments.append(
                json.loads(((args.organ_text_dir or root) / name).read_text(encoding="utf-8"))
            )
    splits = ["train", "valid"] if args.split == "both" else [args.split]
    prepared = {}
    for split in splits:
        labels = load_table(
            root / "multi_abnormality_labels" / f"{split}_predicted_labels.csv", PATHOLOGIES_18
        )
        report_name = "validation" if split == "valid" else "train"
        reports = load_table(
            root / "radiology_text_reports" / f"{report_name}_reports.csv",
            ["Findings_EN", "Impressions_EN"],
        )
        rows, missing = [], []
        ordered = sorted(set(labels.index) & set(reports.index), key=relative_volume)
        label_rows = labels.loc[:, list(PATHOLOGIES_18)].to_numpy(dtype=np.float32)
        label_index = labels.index.get_indexer(ordered)
        organ_columns = {o: [PATHOLOGIES_18.index(c) for c in ORGAN_PATHOLOGIES[o]] for o in ORGANS}

        def paths(name):
            rel = relative_volume(name)
            image = root / f"processed_{split}_images" / rel
            mask = root / f"processed_{split}_masks" / rel
            return image, mask, image.is_file() and mask.is_file()

        with ThreadPoolExecutor(max_workers=8) as pool:
            pairs = list(pool.map(paths, ordered))
        for name, index, (image, mask, exists) in zip(ordered, label_index, pairs):
            if not exists:
                missing.append(name)
                continue
            study = volume_name_to_accession_root(name)
            values = label_rows[index]
            if not np.isin(values, [0, 1]).all():
                raise ValueError(f"Expected 18 binary labels: {name}")
            report = reports.loc[name]
            row = dict(
                volume_name=name,
                accession_root=study,
                image=os.path.relpath(image, out),
                mask=os.path.relpath(mask, out),
                labels=values.tolist(),
                text=combine_report(report.Findings_EN, report.Impressions_EN),
            )
            if split == "train":
                orgs = records[study]["organs"]
                row["organ_texts"] = {}
                for organ in ORGANS:
                    concept = dict(
                        zip(
                            ORGAN_PATHOLOGIES[organ],
                            values[organ_columns[organ]].astype(int).tolist(),
                        )
                    )
                    if orgs[organ]["concept"] != concept or int(orgs[organ]["abn"]) != int(
                        any(concept.values())
                    ):
                        raise ValueError(f"Hierarchy disagrees with study CSV: {study}/{organ}")
                    desc, conc = [
                        sanitize_text((m.get(study) or {}).get(organ, "")) for m in fragments
                    ]
                    row["organ_texts"][organ] = desc or conc or ORGAN_NORMAL_TEMPLATES[organ]
            rows.append(row)
        if not rows:
            raise ValueError(f"No paired volumes found for {split}. Check input paths.")
        if args.reference_cohort is True and len(rows) != REFERENCE_COUNTS[split]:
            raise ValueError(
                f"Expected {REFERENCE_COUNTS[split]} volumes for {split}, found {len(rows)}."
            )
        if reference is not None:
            names = "".join(row["volume_name"] + "\n" for row in rows)
            expected = reference["splits"][split]
            signature = hashlib.new(reference["algorithm"], names.encode()).hexdigest()
            if len(rows) != expected["count"] or signature != expected["ordered_volumes"]:
                raise ValueError(f"Cohort differs in membership or ordering for {split}.")
        prepared[split] = dict(classes=list(PATHOLOGIES_18), rows=rows)
        print(f"{split}: {len(rows)} matched, {len(missing)} missing image/mask pairs.", flush=True)
        save_json(out / f"{split}_missing.json", missing)
    studies = {}
    for split in ("train", "valid"):
        manifest = prepared.get(split)
        if manifest is None and (out / f"{split}.json").is_file():
            manifest = json.loads((out / f"{split}.json").read_text(encoding="utf-8"))
        if manifest:
            studies[split] = {row["accession_root"] for row in manifest["rows"]}
    if studies.get("valid", set()) & (studies.get("train", set()) | set(records)):
        raise ValueError("Detected study overlap between training and validation splits.")
    for split, manifest in prepared.items():
        save_json(out / f"{split}.json", manifest)
    if training:
        save_json(out / "hierarchy.json", {k: {"organs": r["organs"]} for k, r in records.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["both", "train", "valid"], default="both")
    parser.add_argument(
        "--organ-text-dir",
        type=Path,
        help="Directory containing desc_info.json and conc_info.json; defaults to --root",
    )
    parser.add_argument("--hierarchy", type=Path, help="Study-level training hierarchy JSONL")
    parser.add_argument(
        "--reference-cohort",
        nargs="?",
        type=Path,
        const=True,
        metavar="PATH",
        help="Verify standard split counts, or supply a cohort hash manifest JSON.",
    )
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
