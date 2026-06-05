import unittest

import numpy as np

from src.mcl_serial import extract_clusters, mcl, normalize_rows


class MCLSmallGraphTests(unittest.TestCase):
    def test_two_cluster_graph(self):
        W = np.zeros((6, 6), dtype=np.float32)
        cluster_a = [0, 1, 2]
        cluster_b = [3, 4, 5]

        for cluster in (cluster_a, cluster_b):
            for i in cluster:
                for j in cluster:
                    W[i, j] = 1.0

        W[2, 3] = 0.05
        W[3, 2] = 0.05
        M = normalize_rows(W)

        final_matrix, diagnostics = mcl(
            M,
            expansion_power=2,
            inflation_power=2.0,
            prune_threshold=1e-4,
            max_iter=30,
            convergence_tol=1e-6,
            verbose=False,
        )
        clusters = extract_clusters(final_matrix, threshold=1e-3)
        cluster_sets = {frozenset(cluster) for cluster in clusters}

        self.assertIn(frozenset(cluster_a), cluster_sets)
        self.assertIn(frozenset(cluster_b), cluster_sets)
        self.assertGreaterEqual(len(diagnostics), 1)
        self.assertTrue(np.allclose(final_matrix.sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
