"""Regenerate the README figures.

Runs vlm.main() headless with fixed seeds and saves every figure it would show
into docs/images/ (or the directory given as the first argument).

    uv run python scripts/make_readme_images.py
"""

import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from vlm.data import ShapesDataset

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/images")
out.mkdir(parents=True, exist_ok=True)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# 1. Grid of example dataset images
ds = ShapesDataset()
picks = random.sample(range(len(ds)), 12)
fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
for ax, i in zip(axes.flat, picks):
    img, _, cap = ds[i]
    ax.imshow(img.permute(1, 2, 0).numpy())
    ax.set_title(cap.replace(" ", "\n", 1), fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(out / "dataset_samples.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 2. Figures produced by main(), in the order it shows them
names = iter(
    [
        "embeddings_before_training.png",
        "embeddings_after_training.png",
        "retrieval_image_to_text.png",
        "retrieval_text_to_image.png",
    ]
)


def save_instead_of_show(*_, **__):
    fig = plt.gcf()
    fig.savefig(out / next(names, "extra.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


plt.show = save_instead_of_show

from vlm.main import main  # noqa: E402

main()
