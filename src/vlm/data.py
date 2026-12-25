import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

colors = [
    "red",
    "green",
    "blue",
    "yellow",
    "purple",
    "orange",
    "pink",
    "brown",
    "gray",
]
shapes = ["square", "circle", "triangle"]
positions = [
    "left",
    "center",
    "right",
    "top",
    "bottom",
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
]


def draw_sample(color, shape, position, img_size=32):
    img = Image.new("RGB", (img_size, img_size), "white")
    draw = ImageDraw.Draw(img)
    margin = 6
    w = h = img_size - 2 * margin

    # Calculate x coordinates ("left"/"right" also match "top-left", "bottom-right", etc.)
    if "left" in position:
        x0 = margin
        x1 = margin + w // 2
    elif "right" in position:
        x0 = margin + w // 2
        x1 = img_size - margin
    else:  # center or vertical positions
        x0 = margin + w // 4
        x1 = margin + 3 * w // 4

    # Calculate y coordinates ("top"/"bottom" also match "top-left", "bottom-right", etc.)
    if "top" in position:
        y0 = margin
        y1 = margin + h // 2
    elif "bottom" in position:
        y0 = margin + h // 2
        y1 = img_size - margin
    else:  # center or horizontal positions
        y0 = margin + h // 4
        y1 = margin + 3 * h // 4

    if shape == "square":
        draw.rectangle([x0, y0, x1, y1], fill=color, outline="black")
    elif shape == "circle":
        draw.ellipse([x0, y0, x1, y1], fill=color, outline="black")
    else:  # triangle
        draw.polygon(
            [((x1 + x0) // 2, y0), (x0, y1), (x1, y1)], fill=color, outline="black"
        )
    return img


class ShapesDataset(Dataset):
    def __init__(self):
        self.images = []
        self.captions = []

        for c in colors:
            for s in shapes:
                for p in positions:
                    img = draw_sample(c, s, p)
                    cap = f"{c} {s} {p}"

                    self.images.append(
                        torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float()
                        / 255.0
                    )
                    self.captions.append(cap)

        self.vocab, self.word2infdex = self.build_vocab(self.captions)

    def build_vocab(self, texts):
        words = sorted({w for t in texts for w in t.split()})
        vocab = ["CLS"] + words
        word2index = {w: i for i, w in enumerate(vocab)}
        return vocab, word2index

    def encode_text(self, text):
        tokens = [self.word2infdex["CLS"]] + [self.word2infdex[w] for w in text.split()]
        return torch.tensor(tokens, dtype=torch.long)

    def __getitem__(self, idx):
        img = self.images[idx]
        cap = self.captions[idx]
        cap_encoded = self.encode_text(cap)
        return img, cap_encoded, cap

    def __len__(self):
        return len(self.images)
