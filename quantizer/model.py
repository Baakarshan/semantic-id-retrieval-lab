"""Residual quantization on the 32-dimensional encoder representation."""
import torch
from torch import nn
from torch.nn import functional as F


def nearest(rows, centers):
    distance = centers.square().sum(1) - 2 * rows @ centers.T
    return distance.argmin(1)


def residual_ratio(previous, current):
    denominator = previous.square().sum(1).detach() + 1e-8
    return (current.square().sum(1) / denominator).log1p().mean()


class Quantizer(nn.Module):
    def __init__(self, width, k=256):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 32))
        self.decoder = nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, width))
        self.books = nn.ModuleList([nn.Embedding(k, 32) for _ in range(3)])

    @torch.no_grad()
    def initialize(self, rows):
        residual = self.encoder(rows)
        for book in self.books:
            initial = torch.randperm(len(rows), device=rows.device)[:book.num_embeddings]
            if len(initial) < book.num_embeddings:
                raise ValueError("Training catalogue smaller than codebook")
            book.weight.copy_(residual[initial])
            residual = residual - book(nearest(residual, book.weight))

    def forward(self, rows, nrl=False):
        latent = self.encoder(rows)
        residual = latent
        codes = []
        vq_loss = latent.new_zeros(())
        ratio_loss = latent.new_zeros(())
        vectors = []
        for book in self.books:
            index = nearest(residual, book.weight)
            vector = book(index)
            vectors.append(vector)
            codes.append(index)
            vq_loss = vq_loss + F.mse_loss(vector, residual.detach()) + 0.25 * F.mse_loss(vector.detach(), residual)
            next_residual = residual - vector.detach()
            if nrl:
                ratio_loss = ratio_loss + residual_ratio(residual, residual - vector)
            residual = next_residual
        summed = torch.stack(vectors).sum(0)
        straight_through = latent + (summed - latent).detach()
        decoded = self.decoder(straight_through)
        mse = F.mse_loss(decoded, rows)
        return mse + vq_loss + ratio_loss, mse, torch.stack(codes, dim=1)
