import unittest

import numpy as np

from surface.data import KINDS, SIZE, batch, sample
from surface.detectors import Contrast, NormalTexture, SmallCNN
from surface.metrics import auroc, hit, threshold


class Data(unittest.TestCase):
    def test_same_seed_same_images(self):
        a, b = (batch(np.random.default_rng(3), 4, KINDS)[0] for _ in range(2))
        np.testing.assert_array_equal(a, b)

    def test_masks(self):
        rng = np.random.default_rng(0)
        self.assertFalse(sample(rng)[1].any())
        for k in KINDS:
            for _ in range(20):
                m = sample(rng, k)[1]
                self.assertTrue(0 < m.sum() < 0.2 * SIZE * SIZE, k)

    def test_unknown_defect(self):
        with self.assertRaises(ValueError):
            sample(np.random.default_rng(0), "dent")


class Metrics(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([1, 2, 3], [4, 5]), 1.0)
        self.assertEqual(auroc([1, 2, 3], [0]), 0.0)
        self.assertEqual(auroc([1, 1], [1, 1]), 0.5)

    def test_auroc_matches_counting_pairs(self):
        rng = np.random.default_rng(1)
        g, b = rng.integers(0, 20, 50), rng.integers(5, 25, 40)
        pairs = np.mean([(x > y) + 0.5 * (x == y) for x in b for y in g])
        self.assertAlmostEqual(auroc(g, b), pairs)

    def test_threshold_rejects_the_requested_share(self):
        s = np.random.default_rng(2).normal(size=10000)
        self.assertAlmostEqual((s > threshold(s, 0.02)).mean(), 0.02, places=3)

    def test_hit(self):
        heat, mask = np.zeros((20, 20)), np.zeros((20, 20), bool)
        heat[5, 5], mask[8, 5] = 1, True
        self.assertTrue(hit(heat, mask, 3))
        self.assertFalse(hit(heat, mask, 2))


class Detectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = NormalTexture().fit(batch(np.random.default_rng(1), 60)[0])
        cls.good = batch(np.random.default_rng(2), 60)[0]

    def test_normal_texture_distance_is_calibrated(self):
        z = np.concatenate([((self.model.features(i) - self.model.mean) @ self.model.whiten).reshape(-1, 24) for i in self.good[:20]])
        np.testing.assert_allclose(z.var(0).mean(), 1, atol=0.1)

    def test_catches_every_kind_without_having_seen_any(self):
        g = self.model.score(self.good)
        for i, k in enumerate(KINDS):
            bad = batch(np.random.default_rng(10 + i), 40, (k,))[0]
            self.assertGreater(auroc(g, self.model.score(bad)), 0.75, k)

    def test_overall_light_level_does_not_matter(self):
        brighter = np.clip(self.good[:10].astype(int) + 25, 0, 255).astype(np.uint8)
        np.testing.assert_allclose(self.model.score(brighter), self.model.score(self.good[:10]), rtol=0.02)

    def test_beats_the_contrast_rule_on_scratches(self):
        bad = batch(np.random.default_rng(20), 40, ("scratch",))[0]
        rule = Contrast()
        self.assertGreater(auroc(self.model.score(self.good), self.model.score(bad)), auroc(rule.score(self.good), rule.score(bad)))

    def test_cnn_learns_the_defect_it_is_shown(self):
        rng = np.random.default_rng(4)
        bad, masks = batch(rng, 24, ("pinhole",))
        good, empty = batch(rng, 24)
        net = SmallCNN(epochs=1).fit(np.concatenate([bad, good]), np.concatenate([masks, empty]))
        test = batch(rng, 30, ("pinhole",))[0]
        self.assertEqual(net.heat(test[:2]).shape, (2, SIZE, SIZE))
        self.assertGreater(auroc(net.score(self.good), net.score(test)), 0.9)


if __name__ == "__main__":
    unittest.main()
