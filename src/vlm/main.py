import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from vlm.data import ShapesDataset
from vlm.encoder import ImageEncoder, TextEncoder, clip_loss


def show_image(img: torch.Tensor, title: str | None = None, ax=None) -> None:
    """Display a (C, H, W) image tensor with values in [0, 1].

    Pass `ax` to draw into an existing subplot; otherwise a new figure is shown.
    """
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(img.permute(1, 2, 0).numpy())
    if title:
        ax.set_title(title, fontsize=8)
    ax.axis("off")
    if standalone:
        plt.show()


def show_embedding(embedding, title: str | None = None, ax=None) -> None:
    """Display a 1-D embedding as a colored strip.

    Pass `ax` to draw into an existing subplot; otherwise a new figure is shown.
    """
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(8, 1))
    ax.imshow(embedding.reshape(1, -1), aspect="auto", cmap="viridis")
    if title:
        ax.set_title(title, fontsize=8)
    ax.axis("off")
    if standalone:
        plt.show()


def show_sample_embeddings(img, caption, image_emb, text_emb, stage: str) -> None:
    """Show an image (left) next to its image and text embeddings (right)."""
    fig = plt.figure(figsize=(10, 2.5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 4])
    show_image(img, title=caption, ax=fig.add_subplot(grid[:, 0]))
    show_embedding(
        image_emb,
        title=f"Image Embedding ({stage})",
        ax=fig.add_subplot(grid[0, 1]),
    )
    show_embedding(
        text_emb,
        title=f"Text Embedding ({stage})",
        ax=fig.add_subplot(grid[1, 1]),
    )
    fig.tight_layout()
    plt.show()


def topk_text_for_images(
    image_emb, text_emb, val_imgs, val_caps, k=3, idxs=None
) -> None:
    """For each image index, print the k captions most similar to it."""
    if idxs is None:
        idxs = np.random.choice(len(val_caps), size=1, replace=False)
    sims = (image_emb @ text_emb.t()).softmax(dim=1)  # similarity as softmax
    for i in idxs:
        best = sims[i].topk(k).indices.tolist()
        print(f"\nImage {i} best captions:")
        for j in best:
            print("  -", val_caps[j])
        show_image(val_imgs[i].cpu())


def topk_images_for_text(
    image_emb, text_emb, val_imgs, val_caps, k=3, idxs=None
) -> None:
    """For each caption index, show the k images most similar to it."""
    if idxs is None:
        idxs = np.random.choice(len(val_caps), size=1, replace=False)
    sims = (text_emb @ image_emb.t()).softmax(dim=1)
    for i in idxs:
        best = sims[i].topk(k).indices.tolist()
        print(f"\nText '{val_caps[i]}' best images:")
        for j in best:
            show_image(val_imgs[j].cpu(), title=f"match {val_caps[j]}")


def main() -> None:
    DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    EMBED_DIM = 64
    BATCH_SIZE = 16
    EPOCHS = 10
    LR = 3e-4
    TEMPERATURE = 0.07
    NUM_HEADS = 4

    full_dataset = ShapesDataset()
    VOCAB_SIZE = len(full_dataset.vocab)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    image_enc = ImageEncoder(embed_dim=EMBED_DIM).to(DEVICE)
    text_enc = TextEncoder(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        vocab_size=VOCAB_SIZE,
        context_window=4,
    ).to(DEVICE)

    params = list(image_enc.parameters()) + list(text_enc.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR)
    optimizer.zero_grad()

    with torch.no_grad():
        random_idx = random.randrange(len(train_dataset))
        sample_img, sample_tokens, sample_captions = full_dataset[random_idx]
        sample_img = sample_img.unsqueeze(0).to(DEVICE)
        sample_tokens = sample_tokens.unsqueeze(0).to(DEVICE)
        pre_train_image_emb = image_enc(sample_img).squeeze(0).cpu().numpy()
        pre_train_text_emb = text_enc(sample_tokens).squeeze(0).cpu().numpy()

    show_sample_embeddings(
        sample_img.squeeze(0).cpu(),
        sample_captions,
        pre_train_image_emb,
        pre_train_text_emb,
        stage="Before Training",
    )

    # Training loop
    best_val_loss = math.inf
    for epoch in range(EPOCHS):
        image_enc.train()
        text_enc.train()
        training_loss = 0.0
        n = 0
        for batch in train_loader:
            imgs, tokens, _ = batch
            imgs = imgs.to(DEVICE)
            tokens = tokens.to(DEVICE)
            optimizer.zero_grad()
            image_emb = image_enc(imgs)
            text_emb = text_enc(tokens)

            loss = clip_loss(image_emb, text_emb, temperature=TEMPERATURE)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)

        train_loss = training_loss / n if n > 0 else 0

        image_enc.eval()
        text_enc.eval()
        with torch.no_grad():
            v_loss = 0.0
            n = 0

            for batch in val_loader:
                imgs, tokens, _ = batch
                imgs = imgs.to(DEVICE)
                tokens = tokens.to(DEVICE)
                image_emb = image_enc(imgs)
                text_emb = text_enc(tokens)

                v_loss += clip_loss(
                    image_emb, text_emb, temperature=TEMPERATURE
                ).item() * imgs.size(0)
                n += imgs.size(0)

            val_loss = v_loss / n if n > 0 else 0
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        )
        best_val_loss = min(best_val_loss, val_loss)

    image_enc.eval()
    text_enc.eval()
    with torch.no_grad():
        post_train_image_emb = image_enc(sample_img).squeeze(0).cpu().numpy()
        post_train_text_emb = text_enc(sample_tokens).squeeze(0).cpu().numpy()

    show_sample_embeddings(
        sample_img.squeeze(0).cpu(),
        sample_captions,
        post_train_image_emb,
        post_train_text_emb,
        stage="After Training",
    )

    with torch.no_grad():
        val_imgs, val_toks, val_caps = [], [], []
        for imgs, toks, caps in val_loader:
            val_imgs.append(imgs)
            val_toks.append(toks)
            val_caps += list(caps)
        val_imgs = torch.cat(val_imgs).to(DEVICE)
        val_toks = torch.cat(val_toks).to(DEVICE)
        image_emb = image_enc(val_imgs)
        text_emb = text_enc(val_toks)

    topk_text_for_images(image_emb, text_emb, val_imgs, val_caps, k=1)
    topk_images_for_text(image_emb, text_emb, val_imgs, val_caps, k=1)


if __name__ == "__main__":
    main()
