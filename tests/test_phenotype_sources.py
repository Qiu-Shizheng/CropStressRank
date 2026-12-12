"""Offline checks for RAP-DB acquisition and evidence boundaries."""

import hashlib
import io
import json
import unittest
from unittest.mock import patch

from research.phytoadapt import phenotype_sources as ps


def example():
    return {
        "locus": "Os01g1234567", "transcript": "Os01t1234567-01", "gene_symbols": "",
        "traits": "ストレス耐性（塩）; ストレス応答（乾燥）;ストレス耐性（塩・アルカリ）",
        "to": ["TO:0006001 - salt tolerance"],
        "references": {"12345678": {
            "title": "Salt stress", "pubDateYear": "2025", "literatureType": "PubMed",
            "linkTo": "http://www.ncbi.nlm.nih.gov/pubmed/12345678",
        }},
    }


class AuditTests(unittest.TestCase):
    def test_duplicates_are_not_extra_evidence(self):
        row = example()
        isoform = dict(row, transcript="Os01t1234567-02")
        result, loci, pairs = ps.audit([row, row, isoform])
        self.assertEqual((len(loci), len(pairs)), (1, 1))
        self.assertEqual(result["exact_duplicate_rows"], 1)
        self.assertEqual(result["unique_transcripts"], 2)
        self.assertEqual(result["repeated_locus_citation_occurrences"], 2)
        self.assertEqual(result["screening_tiers_rows"], {"same_stress_title_and_to": 3})
        self.assertEqual(result["agri_label_loci"]["salt"]["with_both"], 1)
        self.assertEqual(result["agri_label_loci"]["drought"]["response"], 1)
        self.assertEqual(result["agri_label_loci"]["drought"]["tolerance"], 0)

    def test_no_cross_product_or_substring_admission(self):
        row = example()
        row["to"] = ["TO:0000303 - cold tolerance"] * 2 + ["bad"]
        row["traits"] = "ストレス耐性（塩・アルカリ）"
        result, _, pairs = ps.audit([row])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(result["duplicate_to_entries_in_row"], 1)
        self.assertEqual(result["malformed_to_entries"], 1)
        self.assertEqual(result["screening_tiers_rows"], {"other_stress_lead": 1})
        self.assertNotIn("agri_label_loci", result)
        self.assertEqual(result["stress_loci"]["cold"]["to_only"], 1)
        self.assertEqual(result["stress_loci"]["salt"]["title_only"], 1)

    def test_empty_null_and_mismatched_references(self):
        row = example()
        row["references"]["12345678"]["linkTo"] += "9"
        row["references"]["1"] = None
        result, _, pairs = ps.audit([row, dict(row, references="", to="")])
        self.assertFalse(pairs)
        self.assertEqual(result["null_citations"], 1)
        self.assertEqual(result["unsupported_or_invalid_citations"], 1)
        self.assertEqual(result["screening_tiers_rows"], {"no_usable_citation": 2})

    def test_doi_namespace_and_normalization(self):
        key = "DOI:10.1234/Example"
        ref = dict(literatureType="DOI", linkTo="https://dx.doi.org/" + key,
                   title="Synthetic", pubDateYear=2025)
        self.assertEqual(ps.citation(key, ref), key.replace("Example", "example"))
        self.assertIsNone(ps.citation(key, dict(ref, title="")))

    def test_fail_closed_identity(self):
        with self.assertRaises(ValueError):
            ps.audit([dict(example(), locus="Os02g1234567")])

    @unittest.skipUnless(all((ps.STAGE / f"{n}.json").is_file() for n in ps.SNAPSHOTS),
                         "optional ignored snapshots not staged")
    def test_local_snapshot_replay(self):
        with patch.object(ps, "download", side_effect=AssertionError):
            report = ps.build_report()
        self.assertEqual(report["unique_loci"], 6761)
        self.assertEqual(report["shared_locus_citation_pairs"], 1628)
        self.assertEqual(report["sources"]["agri_genes"]["distinct_tolerance_loci"], 204)
        self.assertEqual(report["admitted"], dict(T1=0, T2=0, tested_null=0,
                                                  training=False, independent_test=False))
        for source in report["sources"].values():
            self.assertEqual(sum(source["screening_tiers_rows"].values()), source["rows"])
        for private in ("gene_symbols", "linkTo", str(ps.STAGE), "transcript\""):
            self.assertNotIn(private, json.dumps(report))


class AcquisitionTests(unittest.TestCase):
    def test_gateway_and_redirect_guards(self):
        with patch.object(ps.socket, "gethostname", return_value="compute"), \
                patch.object(ps, "build_opener") as opener:
            with self.assertRaises(RuntimeError):
                ps.download("agri_genes")
            opener.assert_not_called()
        with self.assertRaises(ValueError):
            ps.NoRedirect().redirect_request()

    def test_invalid_content_never_published(self):
        data = b"[{}]"
        pin = (len(data), hashlib.sha256(data).hexdigest())
        with patch.dict(ps.SNAPSHOTS, {"fixture": pin}), \
                patch.object(ps.socket, "gethostname", return_value="ln02"), \
                patch.object(ps, "build_opener") as opener, patch.object(ps, "atomic_write") as write:
            for body in (b"[]", b"xxxx", data + b"overflow"):
                response = io.BytesIO(body)
                response.status = 200
                response.headers = {}
                response.geturl = lambda: ps.source_url("fixture")
                opener.return_value.open.return_value = response
                with self.assertRaises(ValueError):
                    ps.snapshot("fixture", fetch=True)
            write.assert_not_called()

    def test_offline_missing_never_fetches(self):
        with patch.object(ps.Path, "exists", return_value=False), patch.object(ps, "download") as fetch:
            with self.assertRaises(FileNotFoundError):
                ps.snapshot("agri_genes")
            fetch.assert_not_called()
