# CT-RATE Data Preparation

Obtain CT volumes, radiology reports, metadata, and abnormality labels from the [CT-RATE dataset](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) under its data use terms.

## 1. Volume and Four-Organ Mask Preprocessing

```bash
for split in train valid; do
  python -m hokact.preprocess \
      --split "$split" \
      --image "raw/${split}_fixed" \
      --mask "raw/${split}_mask" \
      --mask-layout total \
      --root data
done
```

- For uncorrected CT-RATE v1 scans, pass `--v1-metadata data/metadata/train_metadata.csv` (or `validation_metadata.csv`).
- If masks are already mapped to IDs `0..4`, pass `--mask-layout grouped`.
- To run TotalSegmentator (`total` task) directly on CT scans, replace `--mask ...` with `--segment`.

| Mask ID | Organ Group | TotalSegmentator (`total` 117-class) IDs |
|---:|---|---|
| `0` | Background | Remaining labels |
| `1` | Lung | `10–14` |
| `2` | Heart | `51, 61` |
| `3` | Esophagus | `15` |
| `4` | Aorta | `52` |

## 2. Expected Directory Layout

```text
data/
  processed_train_images/       processed_train_masks/
  processed_valid_images/       processed_valid_masks/
  radiology_text_reports/       train_reports.csv, validation_reports.csv
  multi_abnormality_labels/     train_predicted_labels.csv, valid_predicted_labels.csv
annotations/
  desc_info.json
  conc_info.json
  hierarchy.jsonl
```

## 3. Organ-Hierarchical Report Extraction

To generate `desc_info.json`, `conc_info.json`, and `hierarchy.jsonl` from `train_reports.csv` and `train_predicted_labels.csv` using RadGraph-XL and a local Qwen3-8B checkpoint:

```bash
python -m hokact.annotate \
    --root data \
    --model assets/qwen3-8b \
    --radgraph-model radgraph-xl \
    --out annotations
```

## 4. Manifest Generation

```bash
# Train + validation manifests
python -m hokact.prepare \
    --root data \
    --hierarchy annotations/hierarchy.jsonl \
    --organ-text-dir annotations \
    --out prepared \
    --reference-cohort

# Validation manifest only
python -m hokact.prepare --root data --split valid --out prepared --reference-cohort
```
