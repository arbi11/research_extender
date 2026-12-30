"""Offline tests for input integrity and strict rerun comparisons."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import portable
from compare_native import fingerprints


class PortableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exact_kit_names_and_contents(self):
        good = {f'{portable.BIN}/{n}': b'fixture' for n in ('fkn', 'femm_headless')}
        manifest = {k: hashlib.sha256(v).hexdigest() for k, v in good.items()}
        (self.root / 'kit_files.json').write_text(json.dumps(manifest))
        examples = [good, {}, dict(good, unexpected=b'extra'),
                    {k: b'changed' for k in good}]
        with patch.object(portable, 'HERE', self.root):
            for i, entries in enumerate(examples):
                kit = self.root / 'fixture.zip'
                with zipfile.ZipFile(kit, 'w') as z:
                    for path, data in entries.items():
                        z.writestr(path, data)
                dest = self.root / str(i)
                if i:
                    with self.assertRaises(ValueError):
                        portable.unpack(kit, dest)
                else:
                    portable.unpack(kit, dest)
                    self.assertTrue(all((dest / k).read_bytes() == v for k, v in good.items()))

    def test_plan_gate_ignores_time_but_detects_selection_and_order(self):
        name = 's2_375_20261220'
        for part in ('first', 'plans'):
            (self.root / part).mkdir()
        prefix = self.root / 'first' / (name + '.json')
        plan = self.root / 'plans' / (name + '.json')
        prefix.write_text('{"paid":{"a":1,"b":2}}')

        def snapshot(seconds, key):
            plan.write_text(json.dumps(dict(seconds=seconds, picks={'direct': [key]})))
            with patch('compare_native.cases', return_value=[(2, 375, 20261220)]):
                return fingerprints(self.root, True)[name]

        first = snapshot(1, 'x')
        self.assertEqual(first, snapshot(2, 'x'))
        self.assertNotEqual(first['choices'], snapshot(1, 'y')['choices'])
        prefix.write_text('{"paid":{"b":2,"a":1}}')
        self.assertNotEqual(first['prefix'], snapshot(1, 'x')['prefix'])

    def test_occupied_port_stops_startup(self):
        with patch('portable.socket.socket') as factory:
            sock = factory.return_value.__enter__.return_value
            sock.bind.side_effect = OSError('occupied')
            with self.assertRaisesRegex(RuntimeError, 'Port 48906 unavailable'):
                portable.check_ports()
            sock.connect.assert_not_called()


if __name__ == '__main__':
    unittest.main()
