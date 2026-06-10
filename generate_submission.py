#!/usr/bin/env python3
"""Regenerate the 1000-image StyleGAN2-ADA (clean-fid selection) submission from seeds.csv.

Typical invocation via Apptainer:
    apptainer exec --nv --bind /home/deepsky/workspace/homeworks/generative_project:/work \\
        sg2ada_sandbox \\
        python /work/final_repro_cleanfid/generate_submission.py \\
            --network /work/final_repro_cleanfid/weights/network-final.pkl \\
            --seeds-csv /work/final_repro_cleanfid/seeds.csv \\
            --outdir /work/final_repro_cleanfid/regenerated

Seeds CSV columns: image,seed,truncation_psi
  - image: output filename (img_0000.png ... img_0999.png)
  - seed:  integer RNG seed passed to np.random.RandomState
  - truncation_psi: per-image truncation value (0.85 or 0.90)

All images use noise_mode='const' and the single checkpoint specified by --network.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
from PIL import Image


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Reproduce clean-fid submission images from seeds.csv."
    )
    parser.add_argument(
        "--network",
        default=str(script_dir / "weights" / "network-final.pkl"),
        help="Path to the StyleGAN2-ADA .pkl checkpoint (default: weights/network-final.pkl).",
    )
    parser.add_argument(
        "--seeds-csv",
        default=str(script_dir / "seeds.csv"),
        help="Path to seeds.csv (default: seeds.csv next to this script).",
    )
    parser.add_argument(
        "--repo",
        default=str(script_dir / ".." / "stylegan2-ada-pytorch"),
        help="Path to stylegan2-ada-pytorch repo root (for dnnlib/legacy imports).",
    )
    parser.add_argument(
        "--outdir",
        default=str(script_dir / "regenerated"),
        help="Output directory for regenerated PNGs.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device: 'cuda' or 'cpu'.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def insert_repo(repo_path: str) -> None:
    """Prepend the repo directory to sys.path so dnnlib and legacy are importable."""
    abs_repo = str(Path(repo_path).resolve())
    if abs_repo not in sys.path:
        sys.path.insert(0, abs_repo)


def load_generator(pkl_path: Path, device: torch.device):
    """Load G_ema from a StyleGAN2-ADA pickle and move to device."""
    import legacy  # noqa: F401 — imported after sys.path insert

    if not pkl_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {pkl_path}\n"
            "Make sure --network points to the correct .pkl file."
        )
    with pkl_path.open("rb") as f:
        data = legacy.load_network_pkl(f)
    G = data["G_ema"].to(device).eval()
    return G


def generate_image(
    G,
    seed: int,
    truncation_psi: float,
    device: torch.device,
) -> Image.Image:
    """Generate a single PIL RGB image from a seed using G_ema.

    Noise mode is always 'const' to match the original selection run.
    """
    z = torch.from_numpy(
        np.random.RandomState(seed).randn(1, G.z_dim)
    ).to(device)
    label = torch.zeros([1, G.c_dim], device=device)

    with torch.no_grad():
        img = G(z, label, truncation_psi=truncation_psi, noise_mode="const")

    # NCHW float32 in [-1, 1] -> HWC uint8
    img = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    img_np = img[0].permute(1, 2, 0).cpu().numpy()  # HWC
    return Image.fromarray(img_np, mode="RGB")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    network_pkl = Path(args.network).resolve()
    seeds_csv = Path(args.seeds_csv).resolve()
    repo_dir = Path(args.repo).resolve()
    outdir = Path(args.outdir).resolve()
    device = torch.device(args.device)

    # Validate repo path before touching sys.path
    if not repo_dir.is_dir():
        sys.exit(
            f"ERROR: --repo directory not found: {repo_dir}\n"
            "Clone or symlink stylegan2-ada-pytorch at that location."
        )

    insert_repo(str(repo_dir))

    # Read CSV — expected columns: image, seed, truncation_psi
    if not seeds_csv.is_file():
        sys.exit(f"ERROR: seeds CSV not found: {seeds_csv}")

    rows: list[dict] = []
    with seeds_csv.open(newline="") as fh:
        reader = csv.DictReader(fh)
        expected_cols = {"image", "seed", "truncation_psi"}
        missing = expected_cols - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"ERROR: seeds.csv is missing columns: {missing}")
        for row in reader:
            rows.append(row)

    if not rows:
        sys.exit("ERROR: seeds.csv contains no data rows.")

    print(f"Network       : {network_pkl}")
    print(f"Seeds CSV     : {seeds_csv}  ({len(rows)} rows)")
    print(f"Output dir    : {outdir}")
    print(f"Device        : {device}")

    outdir.mkdir(parents=True, exist_ok=True)

    # Load the single generator checkpoint
    print(f"Loading checkpoint ...")
    G = load_generator(network_pkl, device)
    print(f"Generator z_dim={G.z_dim}  c_dim={G.c_dim}")

    generated_count = 0
    for row in rows:
        img_name = row["image"]
        seed = int(row["seed"])
        psi = float(row["truncation_psi"])

        img = generate_image(G, seed, psi, device)

        out_path = outdir / img_name
        img.save(str(out_path))
        generated_count += 1

        if generated_count % 100 == 0 or generated_count == len(rows):
            print(f"  {generated_count}/{len(rows)} images written ...")

    # Sanity assertion
    assert generated_count == len(rows), (
        f"BUG: generated {generated_count} images but CSV had {len(rows)} rows."
    )

    print(
        f"\nDone. {generated_count} images saved to: {outdir}\n"
        "To package: zip -j submission_cleanfid_big.zip regenerated/*.png"
    )


if __name__ == "__main__":
    main()
