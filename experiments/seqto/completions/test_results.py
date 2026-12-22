"""Offline regression tests for the public checks and private archive guard."""
import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_results import ROOT, check_archive, check_public


class ResultTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'results'
        shutil.copytree(ROOT / 'results', self.folder)

    def test_public_with_crlf(self):
        for path in self.folder.glob('*.csv'):
            path.write_bytes(path.read_text().replace('\n', '\r\n').encode())
        check_public(self.folder)

    def test_damaged_tables(self):
        for name, column, error in [
            ('runs', 'direct_N', 'Incumbent'),
            ('summary', 'wins', 'paired scores'),
            ('accounting', 'true_budget_per_arm', 'Budget'),
            ('confirmation', 'independent_N', 'Confirmation'),
            ('diversity', 'distinct_direct_so_far', 'Diversity'),
            ('prediction_errors', 'selections', 'Shortlist'),
            ('prediction_errors', 'median_abs_pct', 'fingerprint'),
        ]:
            with self.subTest(name=name, column=column):
                path = self.folder / (name + '.csv')
                rows = list(csv.reader(path.read_text().splitlines()))
                rows[1][rows[0].index(column)] = '999'
                with path.open('w', newline='') as f:
                    csv.writer(f).writerows(rows)
                with self.assertRaisesRegex(ValueError, error):
                    check_public(self.folder)
                shutil.copyfile(ROOT / 'results' / path.name, path)

    def test_untrusted_bytes_rejected_before_unzipping(self):
        path = self.folder / 'wrong.zip'
        with path.open('wb') as f:
            f.truncate(12024125)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            check_archive(path, self.folder)


if __name__ == '__main__':
    unittest.main()
