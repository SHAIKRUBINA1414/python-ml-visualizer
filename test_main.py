import unittest

from main import analyze


class AnalysisTests(unittest.TestCase):
    def test_output_shape_and_metrics(self):
        frame, metrics = analyze()
        self.assertEqual(len(frame), 150)
        self.assertEqual(set(frame['Split']), {'Train', 'Test'})
        self.assertEqual(metrics['test_samples'], 38)
        self.assertEqual(sum(map(sum, metrics['confusion_matrix'])), 38)
        self.assertTrue(0 <= metrics['test_accuracy'] <= 1)
        self.assertEqual(len(metrics['explained_variance_ratio']), 3)


if __name__ == '__main__':
    unittest.main()
