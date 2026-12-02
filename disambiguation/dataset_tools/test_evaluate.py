"""Regression checks for single-frame detection and target metrics."""
import unittest

from evaluate import ap50, match_confusion, target_selected


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.center = [0.4, 0.4, 0.6, 0.6]
        self.corner = [0.75, 0.75, 0.9, 0.9]

    def test_interpolated_ap(self):
        self.assertEqual(ap50([(0.95, True)], 1), 1.0)
        self.assertAlmostEqual(ap50([(0.95, True)], 2), 51 / 101)

    def test_confusion_counts_each_box_once(self):
        truth = [("apple", self.center), ("book", self.center)]
        detections = [(0.95, "apple", self.center), (0.85, "wallet", self.corner)]
        self.assertEqual(match_confusion(truth, detections), {
            ("apple", "apple"): 1,
            ("book", "missed"): 1,
            ("background", "wallet"): 1,
        })

    def test_target_selection_requires_the_correct_instance_and_live_confidence(self):
        truth = [("apple", self.center), ("apple", self.corner)]
        corner = (0.95, "apple", self.corner)
        self.assertTrue(target_selected(truth, [(0.95, "apple", self.center), corner]))
        self.assertFalse(target_selected(truth, [corner]))
        self.assertFalse(target_selected(truth, [(0.79, "apple", self.center), corner]))


if __name__ == "__main__":
    unittest.main()
