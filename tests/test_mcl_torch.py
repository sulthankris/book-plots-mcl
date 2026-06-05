import unittest

import numpy as np

from src.mcl_serial import extract_clusters, mcl, normalize_rows


try:
    import torch

    from src.mcl_torch import mcl_torch
except ImportError:  # pragma: no cover - exercised only when torch is missing
    torch = None
    mcl_torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class MCLTorchTests(unittest.TestCase):
    def _matrix(self):
        W = np.zeros((6, 6), dtype=np.float32)
        for cluster in ([0, 1, 2], [3, 4, 5]):
            for i in cluster:
                for j in cluster:
                    W[i, j] = 1.0
        W[2, 3] = 0.05
        W[3, 2] = 0.05
        return normalize_rows(W)

    def test_torch_cpu_matches_numpy_clusters(self):
        M = self._matrix()
        cpu_final, _cpu_diag = mcl(
            M,
            inflation_power=2.0,
            prune_threshold=1e-4,
            max_iter=30,
            convergence_tol=1e-6,
            verbose=False,
        )
        torch_final, torch_diag = mcl_torch(
            M,
            inflation_power=2.0,
            prune_threshold=1e-4,
            max_iter=30,
            convergence_tol=1e-6,
            verbose=False,
            device="cpu",
        )

        self.assertTrue(np.allclose(torch_final.sum(axis=1), 1.0))
        self.assertLess(float(np.max(np.abs(cpu_final - torch_final))), 1e-5)
        self.assertEqual(extract_clusters(cpu_final), extract_clusters(torch_final))
        self.assertEqual(torch_diag[0]["backend"], "torch")
        self.assertEqual(torch_diag[0]["device"], "cpu")

    def test_torch_cuda_smoke_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        torch_final, torch_diag = mcl_torch(
            self._matrix(),
            inflation_power=2.0,
            prune_threshold=1e-4,
            max_iter=5,
            convergence_tol=0.0,
            verbose=False,
            device="cuda",
        )

        self.assertTrue(np.allclose(torch_final.sum(axis=1), 1.0))
        self.assertTrue(torch_diag[0]["device"].startswith("cuda"))


if __name__ == "__main__":
    unittest.main()
