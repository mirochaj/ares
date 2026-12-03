"""Offline tests for the downloader (no scientific datasets needed)."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from ares.data import download as d


class DownloaderTests(unittest.TestCase):
    def test_profile(self):
        self.assertEqual(sum(len(list(d.items(x, True))) for x in d.STANDARD), 8)
        self.assertEqual(list(d.items('bpass_v1', True))[0][1], 'sed_degraded.tar.gz')

    def test_install_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def fake_fetch(url, path):
                with zipfile.ZipFile(path, 'w') as z:
                    z.writestr('sample.txt', 'scientific data')
            with patch.object(d, 'fetch', side_effect=fake_fetch) as fetch:
                d.install(root, 'wfc3', 'https://example.invalid/IR.zip', 'IR.zip')
                self.assertTrue(d.status(root, 'wfc3', 'IR.zip', True))
                d.install(root, 'wfc3', 'https://example.invalid/IR.zip', 'IR.zip')
                self.assertEqual(fetch.call_count, 1)
            p = root / 'input/wfc3/sample.txt'
            p.write_text('custom')
            self.assertFalse(d.status(root, 'wfc3', 'IR.zip', True))
            with patch.object(d, 'fetch', side_effect=fake_fetch):
                with self.assertRaises(FileExistsError):
                    d.install(root, 'wfc3', 'https://example.invalid/IR.zip', 'IR.zip')
            self.assertEqual(p.read_text(), 'custom')

    def test_preserve_bundled_planck_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d.seed_resources(root)
            rel = 'config/settings_planck_Dec17.py'
            config = root / 'input/planck' / rel
            original = config.read_bytes()
            name = 'COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE_R3.00.zip'
            bestfit = 'base/plikHM_TTTEEE_lowl_lowE/base_plikHM_TTTEEE_lowl_lowE.minimum'
            def fake_fetch(url, path):
                with zipfile.ZipFile(path, 'w') as z:
                    z.writestr(rel, 'different archive configuration')
                    z.writestr(bestfit, 'test parameters')
            with patch.object(d, 'fetch', side_effect=fake_fetch):
                d.install(root, 'planck', 'https://example.invalid/test.zip', name)
                self.assertTrue(d.status(root, 'planck', name, True))
                self.assertEqual(config.read_bytes(), original)
                d.receipt_path(root, 'planck', name).unlink()
                config.write_text('user modification')
                with self.assertRaises(FileExistsError):
                    d.install(root, 'planck', 'https://example.invalid/test.zip', name)
                self.assertEqual(config.read_text(), 'user modification')

    def test_archive_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'bad.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('../escape', 'bad')
            with self.assertRaises(ValueError):
                d.unpack(archive, root / 'extract')
            self.assertFalse((root / 'escape').exists())


if __name__ == '__main__':
    unittest.main()
