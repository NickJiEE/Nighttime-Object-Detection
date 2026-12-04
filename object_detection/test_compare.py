import tempfile
import unittest
from pathlib import Path
from compare import read_labels, match_counts, images_in

class EvaluationTests(unittest.TestCase):
    def test_duplicate_predictions_are_false_positives(self):
        p = {'class_id': 0, 'confidence': .9, 'xyxyn': [0,0,1,1]}
        self.assertEqual(match_counts([p,p], [(0,[0,0,1,1])]), (1,1,0))

    def test_wrong_class_cannot_match(self):
        p = {'class_id': 2, 'confidence': .9, 'xyxyn': [0,0,1,1]}
        self.assertEqual(match_counts([p], [(0,[0,0,1,1])]), (0,1,1))

    def test_empty_predictions_count_misses(self):
        self.assertEqual(match_counts([], [(0,[0,0,1,1])]), (0,0,1))

    def test_annotation_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'label.txt'
            with self.assertRaises(ValueError): read_labels(p,[0,2])
            p.write_text('')
            self.assertEqual(read_labels(p,[0,2]), [])
            for invalid in ['1 .5 .5 .2 .2', '0 .9 .5 .4 .2', '0 nan .5 .2 .2', '0 .5 .5 0 .2']:
                p.write_text(invalid)
                with self.assertRaises(ValueError): read_labels(p,[0,2])
            p.write_text('2 .5 .5 .2 .2')
            self.assertEqual(read_labels(p,[0,2])[0][0], 2)

    def test_duplicate_stems_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'a.png').touch()
            (Path(tmp)/'a.jpg').touch()
            with self.assertRaises(ValueError): images_in(tmp)

if __name__ == '__main__':
    unittest.main()
