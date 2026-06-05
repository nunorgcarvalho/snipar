import os
import tempfile
import unittest

import numpy as np

from snipar.gtarray import gtarray
from snipar.map import get_map_positions


class TestMapLoading(unittest.TestCase):
    def test_get_map_positions_resolves_chromosome_specific_map_pattern(self):
        gts = gtarray(
            np.array([[0.0, 1.0], [1.0, 2.0]]),
            np.array(['id1', 'id2']),
            sid=np.array(['s1', 's2']),
            pos=np.array([100, 200]),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            map_prefix = os.path.join(tmpdir, 'chr_@')
            with open(os.path.join(tmpdir, 'chr_2.txt'), 'w') as handle:
                handle.write('pposition gposition\n')
                handle.write('100 0.1\n')
                handle.write('200 0.2\n')
            positions = get_map_positions(map_prefix, gts, chrom=2)
        np.testing.assert_allclose(positions, np.array([0.1, 0.2]))

    def test_get_map_positions_uses_map_range_for_coverage(self):
        gts = gtarray(
            np.array([[0.0, 1.0, 2.0, 0.0], [1.0, 2.0, 1.0, 2.0]]),
            np.array(['id1', 'id2']),
            sid=np.array(['s1', 's2', 's3', 's4']),
            pos=np.array([110, 150, 190, 250]),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = os.path.join(tmpdir, 'chr_2.txt')
            with open(map_path, 'w') as handle:
                handle.write('pposition gposition\n')
                handle.write('100 0.0\n')
                handle.write('200 1.0\n')
            positions = get_map_positions(map_path, gts, chrom=2)
        np.testing.assert_allclose(positions[:3], np.array([0.1, 0.5, 0.9]))
        self.assertTrue(np.isnan(positions[3]))


if __name__ == '__main__':
    unittest.main()
