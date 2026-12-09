"""Numerical regression checks: python -m unittest discover -s experiments -p test_embedding_distances.py."""
import unittest
import numpy as np
from embedding_distances import profile_geometry, normalize_distances, extract_embeddings


class GeometryTests(unittest.TestCase):
    def test_known_triangle_and_block_boundaries(self):
        x = np.array([[0., 0.], [3., 0.], [0., 4.]])
        for block in [1, 2, 20]:
            c, d, p = profile_geometry(x, block_size=block)
            np.testing.assert_allclose(c, [1, 4/3])
            np.testing.assert_allclose(d, [5/3, np.sqrt(52)/3, np.sqrt(73)/3])
            np.testing.assert_allclose(p, [3.5, 4, 4.5])

    def test_scale_and_rotation(self):
        x = np.array([[1., 0.], [2., 1.], [0., 3.]])
        q = np.array([[0., -1.], [1., 0.]])
        _, d, p = profile_geometry(x)
        _, rotated, _ = profile_geometry(x @ q + 10)
        _, scaled, _ = profile_geometry(7*x)
        np.testing.assert_allclose(d, rotated)
        np.testing.assert_allclose(normalize_distances(d), normalize_distances(scaled))

    def test_duplicates_singletons_and_cosine(self):
        _, d, p = profile_geometry([[2., 1.], [2., 1.]])
        np.testing.assert_array_equal(d, [0, 0])
        np.testing.assert_array_equal(p, [0, 0])
        np.testing.assert_array_equal(normalize_distances(d), [0, 0])
        _, d, p = profile_geometry([[2., 1.]])
        np.testing.assert_array_equal(p, [0])
        _, d, p = profile_geometry([[1., 0.], [0., 1.]], metric="cosine")
        np.testing.assert_allclose(d, [1 - 1/np.sqrt(2)]*2)
        np.testing.assert_allclose(p, [1, 1])
        with self.assertRaises(ValueError):
            profile_geometry([[1., 0.], [-1., 0.]], metric="cosine")
        with self.assertRaises(ValueError):
            profile_geometry([[float('nan')]])

    def test_embedding_extraction_excludes_special_tokens(self):
        import torch
        from types import SimpleNamespace
        layer = torch.nn.Embedding.from_pretrained(torch.tensor([[1., 2.], [3., 4.], [99., 99.]]))
        for attr in ["item_embedding", "item_codes_layer"]:
            model = SimpleNamespace(**{attr: layer})
            np.testing.assert_array_equal(extract_embeddings(model, [1, 0], "cpu"), [[3, 4], [1, 2]])


if __name__ == "__main__":
    unittest.main()
