import torch
import math
from abc import ABC, abstractmethod
import torch.nn as nn
import torch.nn.functional as F
from pe import RoPELayer
from loguru import logger


# ----------------------------------------------
#    Globals
# ----------------------------------------------




# ----------------------------------------------
#    Abstract methods
# ----------------------------------------------
class BaseAttention(nn.Module, ABC):
    def __init__(self,
                 d_model,
                 n_heads,
                 dropout=0.1):
        super(BaseAttention, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.n_heads = n_heads

    @abstractmethod
    def forward(self, query, key, value, mask=None):
        pass

    
# ----------------------------------------------
#    Attention layer
# ----------------------------------------------


class DSA(BaseAttention):
    def __init__(self,
                d_model,
                n_heads,
                rank,
                rope_dim,
                nope_dim,
                dropout=0.1,
                topk = 5):
        super().__init__(d_model=d_model,
                        n_heads=n_heads,
                        dropout=dropout)
        
        # number of dimension
        self.hk_dim = self.d_model // self.n_heads
        self.rope_dim = rope_dim
        self.hr_dim = rope_dim // self.n_heads
        self.nope_dim = nope_dim
        self.hn_dim = nope_dim // self.n_heads
        self.rank = rank

        # Q matrix
        self.q_down = nn.Linear(d_model, rank)
        self.q_up = nn.Linear(rank, nope_dim)
        self.q_r = nn.Linear(rank, rope_dim)

        # KV matrix
        self.kv_down = nn.Linear(d_model, rank)
        self.k_up = nn.Linear(rank, nope_dim)
        self.k_r = nn.Linear(rank, rope_dim)
        self.v_up = nn.Linear(rank, nope_dim)

        # output
        self.fuse = nn.Linear(self.hn_dim, self.hk_dim)

        # rope
        self.rope = RoPELayer()

        # norm layer
        self.rms_norm = nn.RMSNorm(rank)

        # indexer
        self.qi_up = nn.Linear(rank, d_model)
        self.ki_up = nn.Linear(rank, self.hk_dim)
        self.w = nn.Linear(d_model, self.n_heads)

        # topk
        self.topk = topk

    def _lightning_indexer(self, x):
            """
            Args:
                c_q(torch.tensor): shape is (bs, seq_len, d_model)
                c_k(torch.tensor): shape is (bs, seq_len, d_model)
            """
            bs = x.shape[0]
            c_q = self.rms_norm(self.q_down(x))
            c_k = self.rms_norm(self.kv_down(x))

            qi = self.qi_up(c_q).view(bs, -1, self.n_heads, self.hk_dim)
            qi_nope, qi_rope = torch.split(qi, [self.hn_dim, self.hr_dim], -1)
            qi = torch.concat([qi_nope, self.rope(qi_rope)], dim=-1) # (bs, seq_len, n, hk_dim)

            ki = self.ki_up(c_k)
            ki_nope, ki_rope = torch.split(ki, [self.hn_dim, self.hr_dim], -1)
            ki = torch.concat([ki_nope, self.rope(ki_rope)], dim=-1) # (bs, seq_len, d_model)

            i_logits = torch.einsum("blnk,btk->blnt", qi, ki) # (bs, seq_len, n_heads, seq_len)
            weights = self.w(x) # (bs, seq_len, n_heads)
            i_score = (weights * F.relu(i_logits)).sum(dim=2)
            return i_score  # (bs, seq_len, seq_len)

    def _topk_select(self, i_score,):
        return i_score.topk(self.topk, dim=-1)[1]

    def _scale_product_attention(self, q, k, v, mask, topk_idx, dropout: bool = True):
        """
        Args:
            q(torch.tensor): shape of q is (bs, seq_len, n_heads, hk_dim)
        """
        score = torch.einsum("blnk,btnk->bnlt", q, k) / (math.sqrt(self.hn_dim + self.hr_dim))

        idx_mask = torch.full((q.shape[0], q.shape[1], k.shape[1]),
                              float("-inf"))
        idx_mask = idx_mask.scatter_(-1, topk_idx, 0)
        score = score + idx_mask.unsqueeze(1)
        if mask is not None:
            score = score + mask.unsqueeze(1)
        
        weights = F.softmax(score, dim=-1)
        
        if dropout:
            weights = self.dropout(weights)
        
        out = torch.einsum("bnlt,bsnk->blnk", weights, v)
        return self.fuse(out)

    def forward(self, x, mask=None):
        """
        Args:
            x(torch.tensor): shape of x is (bs, seq_len, d_model)
        """
        bs = x.shape[0]
        # Q project
        c_q = self.q_down(x)
        c_q = self.rms_norm(c_q)
        q_nope = self.q_up(c_q).view(bs, -1, self.n_heads, self.hn_dim)
        q_rope = self.rope(self.q_r(c_q)).view(bs, -1, self.n_heads, self.hr_dim) # (bs, seq_len, n_heads, hr_dim)
        q = torch.concat([q_nope, q_rope], dim=-1)
        # K project
        c_kv = self.kv_down(x)
        c_kv = self.rms_norm(c_kv)
        k_nope = self.k_up(c_kv).view(bs, -1, self.n_heads, self.hn_dim)
        k_rope = self.rope(self.k_r(c_kv)).view(bs, -1, self.n_heads, self.hr_dim) # (bs, seq_len, n_heads, hr_dim)
        v = self.v_up(c_kv).view(bs, -1, self.n_heads, self.hn_dim)
        k = torch.concat([k_nope, k_rope], dim=-1) # (bs, seq_len, n_heads, hk_dim)
        i_score = self._lightning_indexer(x)

        if mask is not None:
            i_score = i_score + mask
        topk_idx = self._topk_select(i_score)
        out = self._scale_product_attention(q, k, v, mask, topk_idx)
        return out.reshape(bs, -1, self.d_model)

    
def test_dsa():
    bs, seq_len, d_model = 1, 32, 128
    x = torch.randn((bs, seq_len, d_model))
    dsa = DSA(d_model=d_model, n_heads=4, rank=16,
                                rope_dim=32, nope_dim=96)
    out = dsa(x)
    logger.success('it works')


if __name__ == "__main__":
    test_dsa()