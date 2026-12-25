# Tiny CLIP: a vision-language model from scratch

A minimal, CLIP-style vision-language model written in plain PyTorch. An image
encoder and a text encoder are trained together with a contrastive loss so that
each image ends up close to its own caption in a shared embedding space. After
training, the model can match images to captions and captions to images.

The point is to learn how it works. The data is synthetic and the model is
small, so it trains in a few minutes on a laptop CPU or an Apple Silicon GPU,
and the whole thing is about 400 lines of code.

## How it works

```
 image (3×32×32) ──► ImageEncoder ──► 64-d unit vector ─┐
                                                        ├─► similarity matrix ──► contrastive loss
 "red circle top" ──► TextEncoder ──► 64-d unit vector ─┘
```

### Data: synthetic shapes

[`src/vlm/data.py`](src/vlm/data.py) generates every combination of

- **9 colours:** red, green, blue, yellow, purple, orange, pink, brown, gray
- **3 shapes:** square, circle, triangle
- **9 positions:** left, center, right, top, bottom, top-left, top-right,
  bottom-left, bottom-right

That gives **243 images** of 32×32 pixels, each with a caption such as
`"purple square bottom-left"`.

![Example images from the synthetic shapes dataset](docs/images/dataset_samples.png)

Captions are tokenized word by word with a `CLS` token in front, which gives a
vocabulary of 22 tokens. The dataset is split 80/20 into training and
validation sets.

### Image encoder

Four 3×3 convolutions with stride 2 (3 → 32 → 64 → 128 → 256 channels) shrink
the 32×32 image to a 2×2 feature map. Global average pooling, a linear
projection to 64 dimensions, LayerNorm and L2 normalization follow.

### Text encoder

Each caption's token embeddings are added to learned position embeddings and
passed through one multi-head self-attention layer with 4 heads. The output at
the `CLS` position stands for the whole caption. A linear projection,
LayerNorm and L2 normalization follow.

### Loss

The model uses the symmetric contrastive (InfoNCE) loss from CLIP. In a batch of
*N* image–caption pairs, it builds the *N×N* matrix of cosine similarities,
divided by a temperature (0.07). It then applies cross-entropy in both
directions, image→text and text→image, with the matching pair on the diagonal
as the target.

## Results

These are from one run with seed 0 (`scripts/make_readme_images.py`) on an
Apple Silicon GPU.

### Embeddings before and after training

Each strip is one 64-dimensional embedding, with one coloured cell per
dimension. Before training, the image and text encoders are random, so the
image and its caption get unrelated embeddings:

![Image and text embeddings before training](docs/images/embeddings_before_training.png)

After 10 epochs, the two encoders map the image and its caption to almost the
same vector:

![Image and text embeddings after training](docs/images/embeddings_after_training.png)

### Loss

| Epoch | Train loss | Val loss |
| ----: | ---------: | -------: |
|     1 |      2.838 |    2.690 |
|     3 |      2.321 |    1.419 |
|     5 |      0.598 |    0.530 |
|    10 |      0.348 |    0.284 |

The loss starts near ln(16) ≈ 2.77, which is chance level for a batch of 16
pairs, and drops sharply around epoch 3, once the encoders start to align.

### Retrieval on the validation set

| Image → text | Text → image |
| :---: | :---: |
| ![Validation image of a purple square](docs/images/retrieval_image_to_text.png) | ![Best-matching image for "red circle bottom-right"](docs/images/retrieval_text_to_image.png) |
| Top caption: **purple square top** ✅ | Query: **red circle bottom-right** ✅ |

## Quickstart

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/azeembootwala/VLM.git
cd VLM
uv sync          # create .venv and install dependencies
uv run vlm       # train and evaluate
```

Each run does the following:

1. Shows a sample image next to its image and text embeddings **before
   training**, which are still random.
2. Trains for 10 epochs and prints the training and validation loss each epoch.
3. Shows the same sample's embeddings again **after training**.
4. Encodes the whole validation set and runs two retrieval demos:
   - **image → text:** prints the best-matching caption for a random image
   - **text → image:** shows the best-matching image for a random caption

> Figures open in a matplotlib window and pause the script. Close each window
> to continue.

Training runs on the Apple Silicon GPU (`mps`) when available and on the CPU
otherwise.

## Configuration

The hyperparameters are set at the top of `main()` in
[`src/vlm/main.py`](src/vlm/main.py):

| Name          | Default | Meaning                                   |
| ------------- | ------- | ----------------------------------------- |
| `EMBED_DIM`   | 64      | Size of the shared embedding space        |
| `NUM_HEADS`   | 4       | Attention heads in the text encoder       |
| `BATCH_SIZE`  | 16      | Image–caption pairs per batch             |
| `EPOCHS`      | 10      | Training epochs                           |
| `LR`          | 3e-4    | AdamW learning rate                       |
| `TEMPERATURE` | 0.07    | Scales the logits in the contrastive loss |

## Project structure

```
.
├── pyproject.toml        # project metadata, dependencies, `vlm` entry point
├── uv.lock               # pinned dependency versions
├── docs/images/          # figures used in this README
├── scripts/
│   └── make_readme_images.py  # regenerates docs/images/
└── src/vlm/
    ├── __init__.py       # exports main()
    ├── data.py           # synthetic shapes dataset and tokenizer
    ├── encoder.py        # ImageEncoder, TextEncoder, clip_loss
    └── main.py           # training loop, plotting and retrieval demos
```

## Development

```bash
uv sync --group dev        # adds jupyter, pytest, ruff
uv run ruff check src      # lint
uv run ruff format src     # format
```

## Ideas to extend it

- Make the temperature a learned parameter (`logit_scale`), as CLIP does.
- Hold out unseen colour–shape–position combinations to test compositional
  generalisation.
- Plot the learned embeddings in 2-D with PCA or t-SNE.
- Swap the CNN for a small Vision Transformer (ViT) using patch embeddings.

## License

[MIT](LICENSE)
