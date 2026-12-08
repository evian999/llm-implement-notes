import torch
import math
from abc import ABC, abstractmethod

class PELayer(ABC):
    def __init__(self, base: int = 10_000):
        self.base = base

    @abstractmethod
    def embed(self, q, k):
        pass

class SinPELayer(PELayer):
    def __init__(self,):
        super().__init__()

    def _get_pos_theta(self, seq_len, d_model):
        pos = torch.arange(seq_len).unsqueeze(-1)
        freq = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(self.base) / d_model)
        )

        pos_sin = torch.sin(pos * freq)
        pos_cos = torch.cos(pos * freq)

        return pos_sin, pos_cos

    def embed(self, x):
        _, seq_len, d_model = x.shape

        pos_sin, pos_cos = self._get_pos_theta(seq_len, d_model)
        pos_emb = torch.zeros((seq_len, d_model))
        pos_emb[...,0::2] = pos_sin
        pos_emb[...,1::2] = pos_cos

        return x + pos_emb

class RoPELayer(PELayer):
    def __init__(self,):
        super().__init__()

    def _get_pos_theta(self, seq_len, d_model, show_shape: bool = False):
        pos = torch.arange(seq_len).unsqueeze(-1) # (L,1)

        freq = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(self.base) / d_model) # (d/2,)
        )

        pos_sin = torch.sin(pos * freq) # shape of pos_sin is (L,d/2)
        pos_cos = torch.cos(pos * freq)

        pos_sin = torch.hstack([pos_sin, pos_sin],)
        pos_cos = torch.hstack([pos_cos, pos_cos],)

        if show_shape:
            print(f'shape of pos_sin is {pos_sin.shape}')

        return pos_sin, pos_cos

    def embed(self, q, k, show_q_example: bool = False):
        """
        Args:
            q/k(torch.tensor): tensor with shape (bs, seq_len, d_model)
        """
        _, seq_len, d_model = q.shape

        # get theta
        pos_sin, pos_cos = self._get_pos_theta(seq_len, d_model)

        pos_sin = pos_sin.unsqueeze(0)
        pos_cos = pos_cos.unsqueeze(0)

        # rotate half matrix
        q2 = torch.stack([-q[...,1::2], q[...,0::2]], dim=-1).view(q.shape)
        k2 = torch.stack([-k[...,1::2], k[...,0::2]], dim=-1).view(k.shape)

        if show_q_example:
            print(f'q: {q[0,0,0:6]}')
            print(f'q2: {q2[0,0,0:6]}')

        q_pos = pos_cos * q + pos_sin * q2
        k_pos = pos_cos * k + pos_sin * k2

        return q_pos, k_pos


