# HOKA-CT

Official PyTorch implementation for [**Learning Anatomy-Grounded CT Vision-Language Representations with Organ-Hierarchical Report Knowledge**](https://arxiv.org/abs/2607.10953v1) (CT-RATE data preparation, two-stage pretraining, and evaluation).

## 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

Download the `BiomedVLP-CXR-BERT-specialized` text encoder into `assets/cxrbert`:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "microsoft/BiomedVLP-CXR-BERT-specialized",
    revision="5157bdba1437a3aed316dacb1a5b68edf96b9902",
    local_dir="assets/cxrbert",
    allow_patterns=["*.py", "*.json", "vocab.txt", "model.safetensors"],
)
PY
```

Optional packages for raw v1 NIfTI correction, TotalSegmentator mask generation, and RadGraph-XL report parsing:

```bash
pip install -e ".[extraction]"
```

## 2. Pretrained Checkpoints and Extracted Metadata

Download the released weights and Qwen3-8B extracted report metadata from Google Drive ([HOKA-CT Checkpoints](https://drive.google.com/drive/folders/18fBVlyfXc25yeuWl5uLa7kTo2Ps8YZUq)) and place them as follows:

- `assets/stage_1_hokact.pth` — Stage 1 pretrained checkpoint
- `assets/stage_2_hokact.pth` — Stage 2 aligned checkpoint
- `annotations/hierarchy.jsonl`, `annotations/desc_info.json`, `annotations/conc_info.json` — Extracted CT-RATE training organ hierarchy and text spans

## 3. Data Preparation

See [docs/data_preparation.md](docs/data_preparation.md) for CT-RATE directory layout, NIfTI volume/mask preprocessing (`hokact.preprocess`), and RadGraph-XL + Qwen3-8B report knowledge extraction (`hokact.annotate`).

Build training and validation manifests:

```bash
python -m hokact.prepare \
    --root data \
    --hierarchy annotations/hierarchy.jsonl \
    --organ-text-dir annotations \
    --out prepared \
    --reference-cohort
```

For standalone evaluation only, prepare the validation manifest:

```bash
python -m hokact.prepare --root data --split valid --out prepared --reference-cohort
```

## 4. Training

```bash
# Stage 1: Hierarchy-guided visual evidence learning (exports runs/stage1/stage_1_hokact.pth)
python -m hokact.train \
    --stage 1 \
    --data prepared \
    --out runs/stage1

# Stage 2: Hierarchy-guided structured alignment (exports runs/stage2/stage_2_hokact.pth)
python -m hokact.train \
    --stage 2 \
    --data prepared \
    --out runs/stage2 \
    --stage1-checkpoint runs/stage1/stage_1_hokact.pth \
    --text-model assets/cxrbert
```

Use `--batch-size` and `--encoder-pack` to fit available GPU memory. Stage 1 exports the checkpoint to `runs/stage1/stage_1_hokact.pth`, and Stage 2 exports the aligned checkpoint to `runs/stage2/stage_2_hokact.pth`.

## 5. Evaluation

With `assets/stage_2_hokact.pth` (or `assets/stage_1_hokact.pth`), `prepared/valid.json`, and `assets/cxrbert/` ready:

```bash
# Zero-shot diagnosis (AUROC, ACC, F1, Precision)
python evaluate_checkpoint.py

# Zero-shot diagnosis + retrieval (Img2Img MAP@5/10/50 and Rpt2Img Recall@5/10/50/100)
python evaluate_checkpoint.py --retrieval
```

Evaluate custom checkpoint paths or Stage 1 weights:

```bash
python evaluate_checkpoint.py \
    --checkpoint runs/stage2/stage_2_hokact.pth \
    --manifest prepared/valid.json \
    --text-model assets/cxrbert \
    --out runs/eval-stage2 \
    --retrieval

python -m hokact.evaluate \
    --stage 1 \
    --checkpoint assets/stage_1_hokact.pth \
    --manifest prepared/valid.json \
    --out runs/eval-stage1
```

Outputs (`metrics.json` and `predictions.npz`) are saved to the `--out` directory.

## License

Code is released under the [MIT License](LICENSE). CT-RATE data, derived report metadata, and external pretrained models remain subject to their respective licenses and data use agreements.
