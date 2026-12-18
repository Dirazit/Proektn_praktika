import hashlib
import os
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import download


class DownloadTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows curl")
    def test_certificate_retry_checks_hash(self):
        error = URLError(ssl.SSLCertVerificationError("self-signed certificate"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "archive.zip"
            asset = ("https://example.org/archive.zip", path, hashlib.sha256(b"ok").hexdigest())
            with (
                patch.dict(download.ASSETS, {"test": asset}),
                patch("download.urlopen", side_effect=error),
                patch("download.subprocess.run") as run,
            ):
                def write_result(args, check):
                    self.assertTrue(check)
                    self.assertIn("=https", args)
                    self.assertNotIn("--insecure", args)
                    Path(args[args.index("--output") + 1]).write_bytes(content)

                run.side_effect = write_result
                content = b"bad"
                with self.assertRaises(ValueError):
                    download.fetch("test")
                self.assertEqual(list(path.parent.iterdir()), [])
                content = b"ok"
                self.assertEqual(download.fetch("test").read_bytes(), content)
                self.assertEqual(download.fetch("test"), path)
                self.assertEqual(run.call_count, 2)

    def test_other_network_errors_propagate(self):
        with patch("download.urlopen", side_effect=URLError("timeout")):
            with self.assertRaises(URLError):
                download._download("https://example.org", Path("unused"))
