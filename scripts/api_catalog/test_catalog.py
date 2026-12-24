"""Offline audit. Optional API_INVENTORIES checks exact upstream keys and roles."""
from collections import Counter
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import build
import query
import sources


def read_all():
    return {lib: {row["name"]: row for row in query.read(query.ROOT/f"{lib}.csv.gz")}
            for lib in query.LIBS}


class Catalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_all()
        cls.audit = json.loads((query.ROOT/"sources.json").read_text())

    def test_reconciliation(self):
        for lib, expected in {"numpy": 2695, "scipy": 4666, "torch": 5982}.items():
            audit = self.audit[lib]
            self.assertEqual(audit["sha256"], sources.SOURCES[lib][-1])
            self.assertEqual(audit["entries"], sum(audit["roles"].values()))
            observed = Counter("py:"+r["role"] for r in self.rows[lib].values()
                               if r["origin"] == "sphinx")
            self.assertEqual(sum(observed.values()), expected)
            self.assertEqual(observed, {k: v for k, v in audit["roles"].items()
                                        if k.startswith("py:")})

    @unittest.skipUnless(os.getenv("API_INVENTORIES"), "provide the three pinned inventories")
    def test_official_names(self):
        for lib, rows in self.rows.items():
            entries, audit = sources.inventory(os.environ["API_INVENTORIES"], lib)
            self.assertEqual(entries, {n: (r["role"], r["source"]) for n, r in rows.items()
                                       if r["origin"] == "sphinx"})
            self.assertEqual(audit["roles"], self.audit[lib]["roles"])

    def test_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"numpy.inv").write_bytes(b"changed source")
            with self.assertRaises(ValueError):
                sources.inventory(tmp, "numpy")

    def test_alias_evidence(self):
        for edge in query.read(query.ROOT/"aliases.csv.gz"):
            lib = self.rows[edge["library"]]
            self.assertEqual(lib[edge["name"]]["canonical"], lib[edge["other"]]["canonical"])
        self.assertEqual(self.rows["torch"]["torch.concat"]["canonical"], "torch.cat")
        self.assertEqual(self.rows["numpy"]["numpy.abs"]["canonical"], "numpy.absolute")
        self.assertNotEqual(self.rows["numpy"]["numpy.ndarray.sum"]["canonical"],
                            self.rows["numpy"]["numpy.matrix.sum"]["canonical"])

    def test_counting(self):
        for rows in self.rows.values():
            totals = Counter(r["canonical"] for r in rows.values())
            for r in rows.values():
                key = r["canonical"]
                self.assertEqual(rows[key]["canonical"], key)
                self.assertEqual(int(r["aliases"]), totals[key]-1)
                if r["scope"] in build.COUNTED:
                    self.assertEqual(rows[key]["counted"], "1")
                self.assertEqual(int(r["counted"]),
                                 int(r["scope"] in build.COUNTED and key == r["name"]))

    def test_status(self):
        roadmap = (query.ROOT.parents[1]/"ROADMAP.md").read_text()
        for items in self.rows.values():
            for row in items.values():
                self.assertIn(row["status"], {"implementada", "parcial", "pendiente", "no_aplicable"})
                self.assertTrue(row["reason"])
                self.assertIn("### "+row["phase"]+" ", roadmap)
                self.assertIn('id="'+row["milestone"].split("#")[1]+'"', roadmap)
                if row["status"] in {"implementada", "parcial"}:
                    self.assertTrue(row["equivalent"] and row["evidence"])
                    for link in row["evidence"].split("|"):
                        self.assertTrue((query.ROOT.parents[1]/link.split("#")[0]).exists())

    def test_metrics(self):
        rows = [r for d in self.rows.values() for r in d.values()]
        with (query.ROOT/"metrics.csv").open() as file:
            frozen = list(csv.DictReader(file))
        self.assertEqual(frozen, [{k: str(v) for k, v in m.items()} for m in build.summarize(rows)])
        for line in frozen:
            self.assertEqual(int(line["unique"]), sum(int(line[k]) for k in
                                                     ("implementada", "parcial", "pendiente")))

    def test_examples(self):
        for name in ("numpy.add", "numpy.linalg.svd", "numpy.load", "torch.nn.Linear.forward",
                     "torch.autograd.grad", "torch.distributed.all_reduce", "torch.optim.SGD",
                     "scipy.special.erf", "scipy.stats.norm.pdf", "scipy.io.loadmat"):
            self.assertIn(self.rows[name.split(".")[0]][name]["scope"], build.COUNTED)
        self.assertEqual(self.rows["numpy"]["numpy.add"]["kind"], "callable_data")
        self.assertEqual(self.rows["torch"]["torch.optim.SGD"]["status"], "parcial")

    def test_partial_add(self):
        names = {r["name"] for items in self.rows.values() for r in items.values()
                 if r["equivalent"] == "eml_recurrence.add"}
        self.assertEqual(names, {"numpy.add", "torch.add", "torch.Tensor.add"})
        for name in names:
            row = self.rows[name.split(".")[0]][name]
            self.assertEqual(row["status"], "parcial")
            self.assertEqual(row["counted"], "1")
            self.assertEqual(row["api"], "unverified")

    def test_cli(self):
        cmd = [sys.executable, query.__file__, "torch.cat", "--aliases", "--library", "torch"]
        lines = subprocess.check_output(cmd, text=True).splitlines()
        self.assertIn("torch.concat", {json.loads(line)["name"] for line in lines})
