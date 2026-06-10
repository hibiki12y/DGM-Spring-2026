# DGM Spring 2026 — Face Generation Challenge: Reproducible Inference

Reproducibility repository for the top-10 submission to the DGM Spring 2026 face-generation challenge.

---

## Model

- **Architecture**: [StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch) (NVlabs)
- **Fine-tuning**: transfer-learned from the official `celebahq-256` pretrained checkpoint; fine-tuned on CelebV-HQ frames at 256×256
- **Final checkpoint**: `network-final.pkl` — 283 MB (< 5 GB course limit); submitted separately via the course assignment upload portal

---

## Repository layout

```
github_repro/
├── README.md
├── requirements.txt           # Python 3.9 / CUDA 11.3 pins
├── seeds.csv                  # 1000 data rows (header + 1000 images) — seed & psi per image
├── generate_submission.py     # deterministic inference script
├── .gitignore
└── weights/
    └── README.md              # sha256 + size; place network-final.pkl here
```

---

## Dependencies — StyleGAN2-ADA repo required

`generate_submission.py` imports `dnnlib` and `legacy` from the NVlabs
[stylegan2-ada-pytorch](https://github.com/NVlabs/stylegan2-ada-pytorch) repository.

**Expected directory layout:**

```
<working_dir>/
├── stylegan2-ada-pytorch/     ← clone here (sibling of this repo's root)
│   ├── dnnlib/
│   ├── legacy.py
│   └── ...
└── github_repro/              ← this repository
    ├── generate_submission.py
    └── ...
```

The script's `--repo` argument defaults to `../stylegan2-ada-pytorch` relative to
`generate_submission.py`. The `insert_repo()` helper prepends that path to `sys.path`
so that `import legacy` and `import dnnlib` resolve correctly.

If you place the StyleGAN2-ADA repo elsewhere, pass the explicit path:

```bash
python generate_submission.py --repo /path/to/stylegan2-ada-pytorch ...
```

Clone the NVlabs repo:

```bash
git clone https://github.com/NVlabs/stylegan2-ada-pytorch
```

---

## How to reproduce

### 1. Obtain the weights

Place `network-final.pkl` in `weights/` (see `weights/README.md` for sha256 + size).

### 2. Install requirements (Python 3.9, CUDA 11.3)

```bash
# torch and torchvision come from the cu113 wheel index
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

Or use the tested container: `nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04`.

### 3. Generate images

```bash
python generate_submission.py \
    --network weights/network-final.pkl \
    --seeds-csv seeds.csv \
    --outdir regenerated
```

This writes exactly **1000 PNG files** — `img_0000.png` through `img_0999.png` — into `regenerated/`.

### 4. Package for submission

```bash
cd regenerated && zip -j ../submission.zip *.png
```

---

## Determinism and seeds

Every generated image is fully determined by `seeds.csv`:

| Component | Mechanism |
|---|---|
| Latent vector | `np.random.RandomState(seed).randn(1, G.z_dim)` — one integer seed per image |
| Truncation | `truncation_psi` stored per row (either `0.85` or `0.90`) |
| Noise | `noise_mode='const'` — fixed noise maps, no randomness |
| cuDNN | `torch.backends.cudnn.deterministic = True`, `benchmark = False` |

Seeds CSV contains 1001 lines (1 header + 1000 data rows). Columns: `image`, `seed`, `truncation_psi`.

**Bitwise stability note:** outputs are bitwise-identical on the same GPU hardware, driver, and
cuDNN version. Across different GPUs, drivers, or cuDNN versions, a per-pixel numeric drift
of at most 1/255 may occur as an inherent property of GPU floating-point inference. This has
no material effect on FID or other metric scores.

---

## Integrity statement

The checkpoint was trained and fine-tuned by the author on CelebV-HQ data.
No external generative services were used to produce the submitted images.
No internet-scraped real images are included in this repository.
