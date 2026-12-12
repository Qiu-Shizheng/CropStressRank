"""Offline checks for exact recovery; never submit jobs or contact GEO."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/phytoadapt"))
from rice_recovery_v2_fetch import SIZE, exact_range
from rice_recovery_v2_verify import assemble
from rice_recovery_v2_audit import index_raw, join, summarize
sys.path.pop(0)


class TransferTests(unittest.TestCase):
    def test_range_including_connect_response(self):
        headers = ("HTTP/1.0 200 Connection established\r\n\r\nHTTP/1.1 206 Partial Content\r\n"
                   "Content-Range: bytes 100-103/{}\r\nContent-Length: 4\r\n\r\n".format(SIZE)).encode()
        self.assertTrue(exact_range(headers, 100, 104, 4))
        self.assertFalse(exact_range(headers, 100, 104, 3))
        self.assertFalse(exact_range(headers, 101, 105, 4))
        for pattern, replacement in [(b"206", b"200"), (str(SIZE).encode(), b"104"),
                                     (b"Length: 4", b"Length: 8"), (b"100-103", b"100-104")]:
            self.assertFalse(exact_range(headers.replace(pattern, replacement), 100, 104, 4))

    @staticmethod
    def part(start, data, digest=None):
        path = Mock()
        path.stat.return_value.st_size = len(data)
        path.read_bytes.return_value = data
        return start, len(data), path, digest

    def test_valid_stream_split_inside_trailer(self):
        raw = b"test" * 300000
        data = gzip.compress(raw)
        out = io.BytesIO()
        result = assemble([self.part(0, data[:-3]), self.part(len(data)-3, data[-3:])], out, len(data))
        self.assertEqual(out.getvalue(), data)
        self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(result["gzip_crc32"], "{:08x}".format(zlib.crc32(raw)))
        self.assertEqual(result["uncompressed_bytes"], len(raw))

    def test_reject_gaps_wrong_digest_crc_truncation_and_trailing_bytes(self):
        data = gzip.compress(b"not an object")
        for parts in [[self.part(1, data)], [self.part(0, data, "wrong")],
                      [self.part(0, data[:5]), self.part(4, data[5:])]]:
            with self.assertRaises(ValueError):
                assemble(parts, io.BytesIO(), len(data))
        damaged = data[:-8] + bytes([data[-8] ^ 1]) + data[-7:]
        for content in (damaged, data[:-1], data + b"extra"):
            with self.assertRaises((ValueError, zlib.error)):
                assemble([self.part(0, content)], io.BytesIO(), len(content))
        with self.assertRaises(ValueError):
            assemble([self.part(0, data)], io.BytesIO(), len(data) + 1)


class ReportTests(unittest.TestCase):
    def test_reconcile_both_population_levels_by_sample(self):
        reports = Path(__file__).resolve().parents[1] / "research/reports"
        result = json.loads((reports / "rice_recovery_v2.json").read_text())
        with (reports / "rice_recovery_v2_populations.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(result["samples"]), 11)
        self.assertEqual(result["exact_matches"], 126139)
        self.assertEqual(result["exact_matches"] + result["raw_only"], result["raw"])
        for level in ("CellAnnotation", "TissueSystem"):
            subset = [r for r in rows if r["level"] == level]
            self.assertEqual({r["author_label"]: int(r["total"]) for r in subset}, result[level])
            for row in subset:
                self.assertEqual(sum(int(row[gsm]) for gsm in result["samples"]), int(row["total"]))
            for gsm, sample in result["samples"].items():
                self.assertEqual(sum(int(row[gsm]) for row in subset), sample["retained"])
                self.assertEqual(sample["raw_only"] + sample["retained"], sample["raw"])


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            dict(gsm="S1", library="Mild.Drought.Rep1", column="1", barcode="A"*16,
                 umi="100", features="50", pt="10"),
            dict(gsm="S2", library="Mild.Drought.Rep2", column="1", barcode="A"*16,
                 umi="200", features="60", pt="12"),
            dict(gsm="S2", library="Mild.Drought.Rep2", column="2", barcode="C"*16,
                 umi="100", features="60", pt="11"),
        ]
        self.expected = {"S1": dict(cells=1, total_counts=100), "S2": dict(cells=2, total_counts=300)}
        self.raw, self.libraries = index_raw(self.records, self.expected)
        self.author = [
            {"author_cell_name": str(i) + "_" + "A"*16, "Identity": "Mild.Drought.R" + str(i),
             "Condition": "Mild.Drought", "nCount_RNA": row["umi"], "nFeature_RNA": row["features"],
             "percent.pt": str(100 * int(row["pt"]) / int(row["umi"])),
             "TissueSystem": "Mesophyll", "CellAnnotation": label}
            for i, (row, label) in enumerate(zip(self.records, ["Mesophyll", "Mesophyll.Precursor"]), 1)
        ]

    def test_same_sequence_two_samples_and_raw_only(self):
        hits, prefixes = join(self.raw, self.libraries, self.author)
        report, populations = summarize(self.raw, self.libraries, hits, prefixes)
        self.assertEqual(report["barcodes_shared_across_libraries"], 1)
        self.assertEqual(report["raw_only"], 1)
        self.assertEqual(report["raw_only_pt_gt10"], 1)
        self.assertEqual(report["retained_pt_gt10"], 0)
        self.assertEqual(populations["CellAnnotation", "Mesophyll"], {"S1": 1})
        self.assertNotIn(("S2", "C"*16), hits)

    def test_reject_bad_links(self):
        for key, value in [("Identity", "Mild.Drought.R2"), ("Condition", "Well.Watered"),
                           ("nCount_RNA", "0"), ("nFeature_RNA", "0"), ("percent.pt", "nan"),
                           ("author_cell_name", "1_" + "G"*16), ("TissueSystem", ""),
                           ("CellAnnotation", "NA"), ("author_cell_name", "1_" + "A"*16 + "-1")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                join(self.raw, self.libraries, [dict(self.author[0], **{key: value}), self.author[1]])
        with self.assertRaises(ValueError):
            join(self.raw, self.libraries, self.author + self.author[:1])
        with self.assertRaises(ValueError):
            index_raw(self.records + self.records[:1], self.expected)


if __name__ == "__main__":
    unittest.main()
