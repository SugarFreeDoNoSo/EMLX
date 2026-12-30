"""Local checks of protocol C and the saved campaign."""
import unittest
from pathlib import Path

import numpy as np

import analyze as a
import rotation as r
from memory import buffers


class Protocol(unittest.TestCase):
    def test_injected_error(self):
        x, g = r.inputs(5, "float32", 2026)
        output = (g, x, x[:2], 0., 0.)
        for bad in (np.nan, 1.):
            with self.assertRaises(ValueError):
                r.errors((*output[:-1], bad), output, "float32")

    def test_quantile(self):
        records = [dict(pair=i, order="AB" if i % 2 else "BA",
                        samples=[[2, 10, (i+1)*2_000_000], [1, 7, 7]]) for i in range(30)]
        result = a.summarize(records, True, 257)
        self.assertEqual(result["a_p95_ms"], 29)
        self.assertEqual(result["a_ms"], 15.5)
        self.assertEqual(a.summarize(records, False, 257)["b_ms"], 7e-6)
        with self.assertRaises(AssertionError):
            a.check_pairs(records[:-1])

    def test_buffers(self):
        self.assertEqual(buffers(32000, 4, "total"),
                         dict(input_bytes=384016, output_bytes=384024))

    def test_timing_grid(self):
        for path in ("main", "repeat", "isolated", "compiled.jsonl", "compiled2.jsonl"):
            cells = a.group(Path(path))
            lengths = r.LENGTHS[:-1] if path in ("repeat", "isolated") else r.LENGTHS
            self.assertEqual(set(cells), grid(lengths))
            for records in cells.values():
                a.check_pairs(records)

    def test_views(self):
        for path in ("views.jsonl", "views2.jsonl"):
            cells = a.group(Path(path))
            self.assertEqual(set(cells), grid(r.LENGTHS, ("views",)))
            for records in cells.values():
                a.check_pairs(records)

    def test_memory(self):
        records = list(a.memory(Path("rss")))
        for backend in ("rust", "eager"):
            keys = {(v["n"], v["dtype"], v["seed"], v["phase"])
                    for v in records if v["backend"] == backend}
            self.assertEqual(keys, grid(r.LENGTHS))
        for item in records:
            self.assertGreaterEqual(item["peak_kib"], item["before_peak_kib"])
            self.assertGreaterEqual(item["requested"], item["live_peak"])


def grid(lengths, phases=r.PHASES):
    return {(n, dtype, seed, p) for n in lengths for dtype in r.TYPES
            for seed in r.SEEDS for p in phases}
