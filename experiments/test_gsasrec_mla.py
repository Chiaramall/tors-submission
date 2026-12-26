import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch
from custom_models.gsasrec import gSASRec
from custom_models.gsasrec_mla import gSASRecMLA

PARAMS = dict(embedding_size=16, n_layers=2, n_heads=4, inner_size=32, dropout_prob=0.5, attn_dropout_prob=0.4,
              reg_weight=0.0, weight_decay=0.0, batch_size=2, epochs=1, learning_rate=0.001, gbce_t=0.75,
              neg_samples=3, max_seq_len=6, reuse_item_embeddings=True, corrected_training=True)
INFO = dict(n_users=2, n_items=10, items=10, users=2)


class GSASRecMLATests(unittest.TestCase):
    def setUp(self):
        self.model = gSASRecMLA(dict(PARAMS, q_lora_rank=4, kv_lora_rank=2, v_head_dim=4), None, INFO)

    def test_parameters_differ_only_in_the_projections(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        d, rq, rkv = 16, 4, 2
        full = 4 * d * d + 4 * d  # nn.MultiheadAttention has biases
        latent = 2 * d * rq + 3 * d * rkv + d * d
        self.assertEqual(count(gSASRec(PARAMS, None, INFO)) - count(self.model), 2 * (full - latent))

    def test_output_ignores_future_and_padding(self):
        self.model.eval()
        a = torch.tensor([[0, 1, 2, 10, 10, 10]])
        b = torch.tensor([[0, 1, 2, 7, 8, 9]])
        torch.testing.assert_close(self.model(a)[:, :3], self.model(b)[:, :3])
        changed = self.model(torch.tensor([[5, 1, 2, 10, 10, 10]]))
        self.assertFalse(torch.allclose(self.model(a)[:, 2], changed[:, 2]))

    def test_training_step_reaches_every_parameter(self):
        self.model.train()
        positives = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 10, 10, 10]])
        negatives = torch.randint(10, (2, 5, 3)).masked_fill((positives[:, 1:] == 10)[:, :, None], 10)
        self.model.train_step((positives, negatives)).backward()
        for name, p in self.model.named_parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
