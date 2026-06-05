import unittest

import numpy as np

from src.cluster_merge import MergeWeights, merge_small_clusters


class ClusterMergeTests(unittest.TestCase):
    def test_merges_singleton_into_similar_large_cluster(self):
        X = np.array(
            [
                [1.0, 0.0],
                [0.95, 0.05],
                [0.9, 0.1],
                [0.98, 0.02],
                [0.0, 1.0],
                [0.1, 0.9],
                [0.2, 0.8],
            ],
            dtype=np.float32,
        )
        affinity = X @ X.T
        clusters = [[0, 1, 2], [4, 5, 6], [3]]
        genres = [
            ["Science Fiction"],
            ["Science Fiction"],
            ["Science Fiction"],
            ["Science Fiction"],
            ["Romance novel"],
            ["Romance novel"],
            ["Romance novel"],
        ]

        merged, metadata = merge_small_clusters(
            clusters,
            X,
            affinity,
            genres=genres,
            min_cluster_size=3,
            min_merge_score=0.05,
            weights=MergeWeights(centroid=0.8, graph=0.1, genre=0.1),
        )

        cluster_sets = {frozenset(cluster) for cluster in merged}
        self.assertIn(frozenset([0, 1, 2, 3]), cluster_sets)
        self.assertIn(frozenset([4, 5, 6]), cluster_sets)
        self.assertEqual(metadata["merged_small_cluster_count"], 1)


if __name__ == "__main__":
    unittest.main()
