"""Synthetic transport fixtures. These files are deliberately not native packages."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

import artifacts as a

SHA = "a" * 40


class Gate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.input = self.root / "in"
        self.output = self.root / "out"
        archive = self.input / "canonical" / a.SDIST
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"fixture")
        self.digest = a.digest(archive)
        for cell, filename in a.targets().items():
            wheel = self.input / cell / filename
            wheel.parent.mkdir()
            wheel.write_bytes(cell.encode())
            receipt = [SHA, self.digest, a.digest(wheel)]
            (wheel.parent / "receipt.txt").write_text("\n".join(receipt))
        self.wheel = wheel

    def collect(self):
        return a.collect(self.input, self.output, SHA, self.digest)

    def command(self, *args):
        return subprocess.check_output(
            [sys.executable, a.ROOT / "scripts/artifacts.py", *args, self.output, SHA],
            cwd=self.root, text=True).strip()

    def staging(self):
        data = json.loads((self.output / a.MANIFEST).read_bytes())
        urls = [dict(filename=r["filename"], size=r["size"], yanked=False,
                     digests={"sha256": r["sha256"]}) for r in reversed(data["files"])]
        return dict(info=dict(name=data["project"], version=data["version"]), urls=urls)

    def test_cli(self):
        trusted = self.command("collect", self.input, self.digest)
        self.assertEqual(len(list(self.output.iterdir())), 22)
        self.assertEqual(self.command("verify", trusted), "verify OK")
        index = self.root / "staging.json"
        index.write_text(json.dumps(self.staging()))
        self.assertEqual(self.command("promote-check", trusted, index), "promote-check OK")

    def test_wrong_receipt(self):
        for line in range(3):
            receipt = self.wheel.parent / "receipt.txt"
            values = receipt.read_text().splitlines()
            old = values.copy()
            values[line] = "bad"
            receipt.write_text("\n".join(values))
            self.assertRaises(ValueError, self.collect)
            receipt.write_text("\n".join(old))

    def test_missing_cell(self):
        self.wheel.parent.rename(self.root / "removed")
        self.assertRaises(ValueError, self.collect)

    def test_extra(self):
        (self.input / "unexpected").mkdir()
        self.assertRaises(ValueError, self.collect)

    def test_wrong_platform(self):
        self.wheel.rename(self.wheel.with_name("other.whl"))
        self.assertRaises(ValueError, self.collect)

    def test_changed_archive(self):
        (self.input / "canonical" / a.SDIST).write_bytes(b"changed")
        self.assertRaises(ValueError, self.collect)

    def test_changed_wheel(self):
        self.wheel.write_bytes(b"changed")
        self.assertRaises(ValueError, self.collect)

    def test_trust(self):
        trusted = self.collect()
        self.assertRaises(ValueError, a.verify, self.output, SHA, "bad")
        self.assertRaises(ValueError, a.verify, self.output, "b" * 40, trusted)
        (self.output / self.wheel.name).write_bytes(b"changed")
        self.assertRaises(ValueError, a.verify, self.output, SHA, trusted)
        (self.output / a.MANIFEST).write_bytes(a.manifest(self.output, SHA))
        self.assertRaises(ValueError, a.verify, self.output, SHA, trusted)

    def test_staging(self):
        self.collect()
        data = json.loads((self.output / a.MANIFEST).read_bytes())
        for mutate in (lambda u: u.pop(), lambda u: u.append(u[0]),
                       lambda u: u[0].update(yanked=True), lambda u: u[0].update(size=0),
                       lambda u: u[0]["digests"].update(sha256="bad")):
            index = self.staging()
            mutate(index["urls"])
            self.assertRaises(ValueError, a.check_index, data, index)
        index = self.staging()
        index["info"]["version"] = "wrong"
        self.assertRaises(ValueError, a.check_index, data, index)

    def test_workflow(self):
        raw = (a.ROOT / ".github/workflows/native-matrix.yml").read_text()
        workflow = yaml.load(raw, Loader=yaml.BaseLoader)
        paths = workflow["on"]["pull_request"]["paths"]
        for name in ["PACKAGE.md", "LICENSE", "examples/**", str(a.MATRIX.relative_to(a.ROOT))]:
            self.assertIn(name, paths)
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.assertNotRegex(raw, r"secrets\.|id-token|twine upload|pypi-publish")
        jobs = workflow["jobs"]
        matrix = jobs["native"]["strategy"]["matrix"]
        labels = {f"tested-{os}-{py}" for os in matrix["os"] for py in matrix["python"]}
        self.assertEqual(labels, set(a.targets()))
        self.assertEqual(jobs["collect"]["needs"], ["archive", "native"])
        self.assertIn("cp first/wheels/*.whl receipt.txt tested/", raw)
        self.assertEqual(jobs["native"]["steps"][-1]["with"]["path"], "tested/")
