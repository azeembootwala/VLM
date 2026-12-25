import torch
import torch.nn.functional as F
from torch import nn


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
        )
        self.projection = nn.Linear(256, embed_dim)
        self.layer_norm1 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.convolutions(x)
        x = x.mean(dim=[2, 3])  # Global average pooling
        x = self.projection(x)
        x = F.normalize(self.layer_norm1(x), dim=-1)
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        vocab_size,
        context_window=4,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_window, embed_dim)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens):
        # L : Total number of items in a sequence
        # N : Batch size
        N, L = tokens.shape
        position_embedding = (
            torch.arange(L, device=tokens.device).unsqueeze(0).expand(N, L)
        )
        token_embeddings = self.token_embedding(tokens)
        position_embeddings = self.position_embedding(position_embedding)
        x = token_embeddings + position_embeddings
        x = self.mha(x, x, x)[0]
        # Using the first token's [cls] embedding as the representation of the entire sequence
        x = x[:, 0]
        x = self.projection(x)
        x = self.norm(x)
        return F.normalize(x, dim=-1)


def clip_loss(image_embedding, text_embedding, temperature):
    logits = image_embedding @ text_embedding.T / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    loss = (loss_i + loss_t) / 2
    return loss
