"""Check that the comparison keeps allocator roles, precisions and confirmation rounds distinct."""

import unittest
from xml.etree import ElementTree

from allocator_report import render
from run_gate import allocator_label


class AllocatorReportTest(unittest.TestCase):
    def test_cross_platform_comparison(self):
        def report(platform, allocator, changes):
            rows = [{"task": "opus_bleu", "compute": "auto", "metric": "tokens_per_sec",
                     "baseline_compute": "int8_float32", "candidate_compute": compute,
                     "phase": phase, "baseline": 100, "candidate": candidate}
                    for phase, compute, candidate in changes]
            return {"platform": platform, "passed": True, "metrics": rows,
                    "allocators": {"baseline": allocator_label(allocator, 0),
                                   "candidate": allocator_label(allocator, 1024)}}

        fragment = render([
            report("Linux x86-64", "MklAllocator",
                   [("initial", "int8_float32", 80), ("confirmation", "int8_float32", 101)]),
            report("Linux ARM64", "AlignedAllocator", [("initial", "float32", 90)]),
        ])
        table = ElementTree.fromstring("<report>" + fragment + "</report>").find("table")
        rows = {row.findtext("th"): [cell.text for cell in row.findall("td")]
                for row in table.findall("tbody/tr")}
        self.assertEqual(rows["Baseline allocator"], ["MklAllocator (cache off)", "AlignedAllocator (cache off)"])
        self.assertEqual(rows["Candidate allocator"], ["CachingAllocator over MklAllocator (1024 MiB after load)",
                                                        "CachingAllocator over AlignedAllocator (1024 MiB after load)"])
        self.assertEqual(rows["Opus-MT · int8_float32 (auto)"], ["-20.0%", "—"])
        self.assertEqual(rows["Opus-MT · int8_float32 (auto) · confirmation"], ["+1.0%", "—"])
        self.assertEqual(rows["Opus-MT · int8_float32 → float32 (auto)"], ["—", "-10.0%"])
