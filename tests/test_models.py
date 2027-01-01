"""Tests of the comparison with other models."""

import unittest

import numpy as np

from tests.helpers import make_wells
from tests.test_detectors import make_windows
from well_monitor.detectors import RecentPast
from well_monitor.models import MODELS, improved_with


class ModelsTest(unittest.TestCase):
    """Check that every model fits into the same detector."""

    @classmethod
    def setUpClass(cls):
        """Create six wells with a fault."""
        cls.wells = make_windows(make_wells(6))

    def test_every_model_finds_a_clear_fault(self):
        """Each model learns the doubled values and returns probabilities."""
        for name, model in MODELS.items():
            found = improved_with(model).train(self.wells, self.wells).probability(self.wells)
            self.assertTrue(((found >= 0) & (found <= 1)).all(), name)
            self.assertGreater(found[self.wells["fault"]].mean(), found[~self.wells["fault"]].mean() + 0.3, name)

    def test_given_trees_equal_the_usual_trees(self):
        """The comparison uses exactly the trees of the improved version."""
        usual, given = (RecentPast(model=model).train(self.wells, self.wells).probability(self.wells)
                        for model in (None, MODELS["Extremely randomised trees"]))
        np.testing.assert_array_equal(usual, given)


if __name__ == "__main__":
    unittest.main()
