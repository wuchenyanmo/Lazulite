# Adapted from openvpi/GAME v1.0.0 (Team OpenVPI, MIT). See THIRD_PARTY_LICENSES.
import torch
from torch import nn


class CyclicRegionEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, cycle_length: int = 3):
        super().__init__()
        self.cycle_length = cycle_length
        self.embedding = nn.Embedding(cycle_length, embedding_dim)

    def forward(self, idx):
        if self.training:
            *B, _ = idx.shape
            shift = torch.randint(0, self.cycle_length, (*B, 1)).to(idx)
            idx = idx + shift
        return self.embedding(idx % self.cycle_length)
