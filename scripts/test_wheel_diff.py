"""Check the diagnostic CLI and its exit status with unmodified wheel inputs."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile, ZipInfo

from wheel_diff import delta, pe_info


class Diagnostics(unittest.TestCase):
    def pair(self, payload, comment, expected):
        with TemporaryDirectory() as folder:
            paths = [Path(folder)/f"{n}.whl" for n in range(2)]
            for path, content, note in zip(paths, [b"x", payload], [b"", comment]):
                with ZipFile(path, "w") as archive:
                    archive.writestr(ZipInfo("test.py"), content)
                    archive.comment = note
            before = [p.read_bytes() for p in paths]
            script = Path(__file__).with_name("wheel_diff.py")
            proc = subprocess.run([sys.executable, script, *paths], capture_output=True)
            self.assertEqual(proc.returncode, expected, proc.stderr)
            self.assertEqual(before, [p.read_bytes() for p in paths])
            return json.loads(proc.stdout)

    def test_exact(self):
        self.assertTrue(self.pair(b"x", b"", 0)["identical"])

    def test_metadata_only(self):
        result = self.pair(b"x", b"changed", 1)
        self.assertEqual(result["members"], [])
        self.assertTrue(result["archive_delta"]["count"])

    def test_member_change(self):
        result = self.pair(b"y", b"", 1)
        self.assertEqual(result["members"][0]["content_delta"]["first"], 0)
        self.assertEqual(delta(b"x", b"xy")["first"], 1)

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows Python")
    def test_pe(self):
        import _socket
        raw = Path(_socket.__file__).read_bytes()
        fields = pe_info(raw)
        offset = fields["coff_offset"]
        self.assertEqual(fields["coff_timestamp"], int.from_bytes(raw[offset:offset+4], "little"))
        self.assertTrue(fields["sections"])
