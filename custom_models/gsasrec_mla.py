# pylint: disable = R0801, E1102, W0221, C0103, W0613, W0235
from typing import Any

import torch
from torch import nn, Tensor

from custom_models.gsasrec import gSASRec
from custom_models.sasrec_mla import LatentAttention
from warprec.data.entities import Interactions
from warprec.utils.registry import model_registry


class LatentEncoderLayer(nn.Module):
    """Encoder layer of gSASRec with latent attention in place of full-rank attention.

    Normalisation, dropout and feed-forward network follow the
    nn.TransformerEncoderLayer used by gSASRec.
    """

    def __init__(
        self,
        embedding_size: int,
        n_heads: int,
        inner_size: int,
        dropout_prob: float,
        q_lora_rank: int,
        kv_lora_rank: int,
        v_head_dim: int,
    ):
        super().__init__()
        self.attn = LatentAttention(
            embedding_size=embedding_size,
            n_heads=n_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            v_head_dim=v_head_dim,
            attn_dropout_prob=dropout_prob,
        )
        self.attn_out_dropout = nn.Dropout(dropout_prob)
        self.ff = nn.Sequential(
            nn.Linear(embedding_size, inner_size),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(inner_size, embedding_size),
            nn.Dropout(dropout_prob),
        )
        self.norm1 = nn.LayerNorm(embedding_size)
        self.norm2 = nn.LayerNorm(embedding_size)

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        x = self.norm1(x + self.attn_out_dropout(self.attn(x, attn_mask)))
        return self.norm2(x + self.ff(x))


@model_registry.register(name="gSASRecMLA")
class gSASRecMLA(gSASRec):
    """gSASRec with Multi-Head Latent Attention.

    Only the attention projections change: loss, negative sampling, prediction
    and the rest of the encoder are those of gSASRec.
    """

    # WarpRec reads the hyperparameters from the annotations of the class itself
    __annotations__ = {
        **gSASRec.__annotations__,
        "q_lora_rank": int,
        "kv_lora_rank": int,
        "v_head_dim": int,
    }

    def __init__(
        self,
        params: dict,
        interactions: Interactions,
        info: dict,
        *args: Any,
        seed: int = 42,
        **kwargs: Any,
    ):
        super().__init__(params, interactions, info, *args, seed=seed, **kwargs)
        del self.transformer_encoder
        self.blocks = nn.ModuleList(
            [
                LatentEncoderLayer(
                    embedding_size=self.embedding_size,
                    n_heads=self.n_heads,
                    inner_size=self.inner_size,
                    dropout_prob=self.attn_dropout_prob,
                    q_lora_rank=self.q_lora_rank,
                    kv_lora_rank=self.kv_lora_rank,
                    v_head_dim=self.v_head_dim,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.blocks.apply(self._init_weights)

    def forward(self, item_seq: Tensor) -> Tensor:
        """Return the encoder output of every position [batch_size, seq_len, embedding_size]."""
        seq_len = item_seq.size(1)
        position_ids = torch.arange(seq_len, device=item_seq.device).expand_as(item_seq)
        h = self.layernorm(self.item_embedding(item_seq) + self.position_embedding(position_ids))
        h = self.emb_dropout(h)

        # Additive mask [batch_size, 1, seq_len, seq_len]: no future and no padding positions
        blocked = torch.ones(seq_len, seq_len, dtype=torch.bool, device=item_seq.device).triu(1)
        blocked = blocked[None, None] | (item_seq == self.n_items)[:, None, None, :]
        attn_mask = torch.zeros_like(blocked, dtype=h.dtype).masked_fill(blocked, -torch.inf)

        for block in self.blocks:
            h = block(h, attn_mask)
        return h
