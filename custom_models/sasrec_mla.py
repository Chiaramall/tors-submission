# pylint: disable=R0801, E1102, W0221, C0103, W0613, W0235
from typing import Any, Optional

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.init import xavier_normal_

from warprec.recommenders.base_recommender import IterativeRecommender, SequentialRecommenderUtils
from warprec.recommenders.losses import BCELoss, EmbLoss
from warprec.data.entities import Interactions, Sessions
from warprec.utils.enums import DataLoaderType
from warprec.utils.registry import model_registry


class LatentAttention(nn.Module):
    """
    MLA-style attention WITHOUT RoPE, using standard additive positional embeddings outside.
    """
    def __init__(
        self,
        embedding_size: int,
        n_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        v_head_dim: int,
        attn_dropout_prob: float,
    ):
        super().__init__()
        assert embedding_size % n_heads == 0, "embedding_size must be divisible by n_heads"

        self.embedding_size = embedding_size
        self.n_heads = n_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.v_head_dim = v_head_dim

        self.qk_head_dim = embedding_size // n_heads

        # Query projections
        if self.q_lora_rank == 0:
            self.wq = nn.Linear(self.embedding_size, self.n_heads * self.qk_head_dim, bias=False)
        else:
            self.wq_a = nn.Linear(self.embedding_size, self.q_lora_rank, bias=False)
            self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_head_dim, bias=False)

        # Key/Value projections (LoRA-like bottleneck)
        self.wkv_a = nn.Linear(self.embedding_size, self.kv_lora_rank, bias=False)
        self.wkv_b = nn.Linear(
            self.kv_lora_rank,
            self.n_heads * (self.qk_head_dim + self.v_head_dim),
            bias=False,
        )

        # Output
        self.wo = nn.Linear(self.n_heads * self.v_head_dim, self.embedding_size, bias=False)

        self.attn_dropout = nn.Dropout(attn_dropout_prob)
        self.softmax_scale = self.qk_head_dim ** -0.5

    def forward(self, x: Tensor, attn_mask: Optional[Tensor]) -> Tensor:
        """
        x: [B, S, E]
        attn_mask: broadcastable to [B, 1, S, S] (additive mask with -inf where blocked)
        """
        bsz, seqlen, _ = x.shape

        # Q
        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_b(self.wq_a(x))
        q = q.view(bsz, seqlen, self.n_heads, self.qk_head_dim).transpose(1, 2)  # [B, H, S, Dq]

        # KV
        kv_latent = self.wkv_a(x)
        kv_projected = self.wkv_b(kv_latent)
        kv = kv_projected.view(bsz, seqlen, self.n_heads, self.qk_head_dim + self.v_head_dim)
        k, v = torch.split(kv, [self.qk_head_dim, self.v_head_dim], dim=-1)
        k = k.transpose(1, 2)  # [B, H, S, Dq]
        v = v.transpose(1, 2)  # [B, H, S, Dv]

        scores = torch.matmul(q, k.transpose(2, 3)) * self.softmax_scale  # [B,H,S,S]
        if attn_mask is not None:
            scores = scores + attn_mask  # additive mask: -inf on forbidden

        attn = F.softmax(scores.float(), dim=-1).type_as(scores)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # [B,H,S,Dv]
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.n_heads * self.v_head_dim)
        return self.wo(out)  # [B,S,E]


class TransformerBlock_PosEmb(nn.Module):
    def __init__(
        self,
        embedding_size: int,
        n_heads: int,
        inner_size: int,
        dropout_prob: float,
        q_lora_rank: int,
        kv_lora_rank: int,
        v_head_dim: int,
        attn_dropout_prob: float,
    ):
        super().__init__()
        self.attn = LatentAttention(
            embedding_size=embedding_size,
            n_heads=n_heads,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            v_head_dim=v_head_dim,
            attn_dropout_prob=attn_dropout_prob,
        )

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
        x = x + self.attn(self.norm1(x), attn_mask)
        x = x + self.ff(self.norm2(x))
        return x


@model_registry.register(name="SASRECMLA")
class SASRECMLA(IterativeRecommender, SequentialRecommenderUtils):
    """
    SASRec backbone but with MLA attention blocks (no RoPE) and additive positional embeddings,
    adapted to WarpRec's SASRec structure.
    """

    DATALOADER_TYPE = DataLoaderType.SEQUENTIAL_LOADER

    embedding_size: int
    n_layers: int
    n_heads: int
    inner_size: int
    q_lora_rank: int
    kv_lora_rank: int
    v_head_dim: int
    dropout_prob: float
    attn_dropout_prob: float
    reg_weight: float
    weight_decay: float
    batch_size: int
    epochs: int
    learning_rate: float
    neg_samples: int
    max_seq_len: int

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

        # Same padding convention as WarpRec SASRec: padding token = self.n_items
        self.item_embedding = nn.Embedding(
            self.n_items + 1, self.embedding_size, padding_idx=self.n_items
        )
        self.position_embedding = nn.Embedding(self.max_seq_len, self.embedding_size)

        self.emb_dropout = nn.Dropout(self.dropout_prob)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock_PosEmb(
                    embedding_size=self.embedding_size,
                    n_heads=self.n_heads,
                    inner_size=self.inner_size,
                    dropout_prob=self.dropout_prob,
                    q_lora_rank=self.q_lora_rank,
                    kv_lora_rank=self.kv_lora_rank,
                    v_head_dim=self.v_head_dim,
                    attn_dropout_prob=self.attn_dropout_prob,
                )
                for _ in range(self.n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(self.embedding_size)

        # losses (same logic as SASRec)
        if self.neg_samples > 0:
            self.main_loss = BCELoss()
        else:
            self.main_loss = nn.CrossEntropyLoss()
        self.reg_loss = EmbLoss()

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            xavier_normal_(module.weight.data)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_dataloader(
        self,
        interactions: Interactions,
        sessions: Sessions,
        low_memory: bool = False,
        **kwargs,
    ):
        return sessions.get_sequential_dataloader(
            max_seq_len=self.max_seq_len,
            neg_samples=self.neg_samples,
            batch_size=self.batch_size,
            low_memory=low_memory,
        )

    def _build_attn_mask(self, item_seq: Tensor) -> Tensor:
        """
        Returns additive mask broadcastable to [B,1,S,S] with -inf where blocked.
        Uses:
        - causal mask (no looking ahead)
        - padding mask (ignore padding positions as keys)
        """
        device = item_seq.device
        bsz, seqlen = item_seq.shape

        # causal: True above diagonal
        causal = torch.triu(torch.ones(seqlen, seqlen, device=device), diagonal=1).bool()  # [S,S]

        # key padding: True where token is padding
        key_padding = (item_seq == self.n_items)  # [B,S]

        # combine -> [B,1,S,S]
        mask = torch.zeros((bsz, 1, seqlen, seqlen), device=device, dtype=torch.float16)
        mask = mask.masked_fill(causal.unsqueeze(0).unsqueeze(0), -torch.inf)
        mask = mask.masked_fill(key_padding.unsqueeze(1).unsqueeze(2), -torch.inf)
        return mask

    def forward(self, item_seq: Tensor, item_seq_len: Tensor) -> Tensor:
        """
        item_seq: [B,S] padded with self.n_items
        item_seq_len: [B]
        """
        device = item_seq.device
        seqlen = item_seq.size(1)

        h = self.item_embedding(item_seq)

        pos_ids = torch.arange(seqlen, dtype=torch.long, device=device).unsqueeze(0).expand_as(item_seq)
        h = h + self.position_embedding(pos_ids)
        h = self.emb_dropout(h)

        attn_mask = self._build_attn_mask(item_seq)  # [B,1,S,S]

        for blk in self.blocks:
            h = blk(h, attn_mask)

        h = self.final_norm(h)

        # last relevant position
        seq_output = self._gather_indexes(h, item_seq_len - 1)  # [B,E]
        return seq_output

    def train_step(self, batch: Any, *args, **kwargs):
        if self.neg_samples > 0:
            item_seq, item_seq_len, pos_item, neg_item = batch
        else:
            item_seq, item_seq_len, pos_item = batch
            neg_item = None

        seq_output = self.forward(item_seq, item_seq_len)

        if self.neg_samples > 0:
            pos_items_emb = self.item_embedding(pos_item)
            neg_items_emb = self.item_embedding(neg_item)

            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output.unsqueeze(1) * neg_items_emb, dim=-1)

            main_loss = self.main_loss(pos_score, neg_score)

            reg_loss = self.reg_weight * self.reg_loss(
                self.item_embedding(item_seq),
                self.item_embedding(pos_item),
                self.item_embedding(neg_item),
            )
        else:
            test_item_emb = self.item_embedding.weight
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            main_loss = self.main_loss(logits, pos_item)

            reg_loss = self.reg_weight * self.reg_loss(
                self.item_embedding(item_seq),
                self.item_embedding(pos_item),
            )

        return main_loss + reg_loss

    @torch.no_grad()
    def predict(
        self,
        user_indices: Tensor,
        *args: Any,
        item_indices: Optional[Tensor] = None,
        user_seq: Optional[Tensor] = None,
        seq_len: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        seq_output = self.forward(user_seq, seq_len)  # [B,E]

        if item_indices is None:
            item_embeddings = self.item_embedding.weight[:-1, :]
            return torch.einsum("be,ie->bi", seq_output, item_embeddings)
        else:
            item_embeddings = self.item_embedding(item_indices)  # [B,S,E]
            return torch.einsum("be,bse->bs", seq_output, item_embeddings)

