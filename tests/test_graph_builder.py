import unittest

import numpy as np

from src.graph_builder import build_topk_similarity_graph


class GraphBuilderTests(unittest.TestCase):
    def test_dense_graph_properties(self):
        X = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.9938837, 0.1104315, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        M = build_topk_similarity_graph(X, k=1, min_similarity=0.05, mode="dense")

        self.assertEqual(M.shape, (4, 4))
        self.assertTrue(np.all(np.diag(M) > 0.0))
        self.assertTrue(np.allclose(M.sum(axis=1), 1.0))
        self.assertFalse(np.isnan(M).any())
        self.assertFalse(np.isinf(M).any())
        self.assertGreater(M[0, 1], 0.0)
        self.assertEqual(M[0, 2], 0.0)

    def test_sparse_graph_properties(self):
        X = np.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )

        M = build_topk_similarity_graph(X, k=1, min_similarity=0.05, mode="sparse")

        self.assertEqual(M.shape, (3, 3))
        self.assertTrue(np.all(M.diagonal() > 0.0))
        self.assertTrue(np.allclose(np.asarray(M.sum(axis=1)).ravel(), 1.0))
        self.assertFalse(np.isnan(M.data).any())

    def test_self_loop_weight_changes_diagonal_mass(self):
        X = np.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
            ],
            dtype=np.float32,
        )

        strong = build_topk_similarity_graph(X, k=1, min_similarity=0.0, self_loop_weight=1.0, mode="dense")
        weak = build_topk_similarity_graph(X, k=1, min_similarity=0.0, self_loop_weight=0.25, mode="dense")

        self.assertGreater(strong[0, 0], weak[0, 0])
        self.assertTrue(np.allclose(weak.sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
