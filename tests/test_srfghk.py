import unittest

import numpy as np

from torch_rheed.simulation import _srfghk, _srfghk_loop


class SurfaceBeamDifferenceTableTests(unittest.TestCase):
    def _check(self, ih, ik, igh_seed, igk_seed):
        nb = len(ih)
        try:
            ref = _srfghk_loop(nb, ih, ik, igh_seed, igk_seed)
        except ValueError:
            # Both versions must refuse a table that would overflow.
            with self.assertRaises(ValueError):
                _srfghk(nb, ih, ik, igh_seed, igk_seed)
            return
        new = _srfghk(nb, ih, ik, igh_seed, igk_seed)
        self.assertEqual(new[0], ref[0])
        self.assertEqual(new[1], ref[1])
        self.assertEqual(new[2], ref[2])
        np.testing.assert_array_equal(new[3], np.asarray(ref[3]).reshape(nb, nb))

    def test_grid_beams_match_reference(self):
        for n in (1, 2, 3):
            ih, ik = [], []
            for h in range(-n, n + 1):
                for k in range(-4 * n, 4 * n + 1):
                    ih.append(h)
                    ik.append(k)
            self._check(ih, ik, [0, 0, n, 1], [0, 0, 0, 2])

    def test_random_beams_and_seeds_match_reference(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            nb = int(rng.integers(1, 40))
            ih = rng.integers(-3, 4, nb).tolist()
            ik = rng.integers(-6, 7, nb).tolist()
            ns = int(rng.integers(1, 6))
            # Seeds may repeat; the first match from index 1 must win.
            igh_seed = rng.integers(-3, 4, ns).tolist()
            igk_seed = rng.integers(-3, 4, ns).tolist()
            self._check(ih, ik, igh_seed, igk_seed)

    def test_empty_seed_matches_reference(self):
        self._check([0, 1, 2], [0, 0, 1], [], [])


if __name__ == "__main__":
    unittest.main()
