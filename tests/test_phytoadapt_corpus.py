import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

# The package initializer imports the model; preparation itself is stdlib-only.
MODULE_PATH = Path(__file__).resolve().parents[1] / "research/phytoadapt/prepare_corpus.py"
SPEC = importlib.util.spec_from_file_location("phytoadapt_prepare_corpus", MODULE_PATH)
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)
PROTEIN_SPECIES = corpus.PROTEIN_SPECIES
assign_components = corpus.assign_components
attach_sequences = corpus.attach_sequences
corpus_audit = corpus.corpus_audit
dna_rc_sha256 = corpus.dna_rc_sha256
normalize_protein = corpus.normalize_protein
prepare_corpus = corpus.prepare_corpus
select_proteins = corpus.select_proteins
sha256 = corpus.sha256


def legacy_row(gene, sequence="AAAACG", species="rice", split="train", family=""):
    return {
        "record_id": "legacy|" + species + "|" + gene,
        "gene_key": species + "|" + gene, "gene_id": gene, "species": species,
        "source": "legacy_source", "sequence": sequence, "split": split,
        "original_split": "original_" + split, "family_id": family,
        "functional_label": 1.0, "functional_mask": True, "protein_present": True,
        "legacy_positive": True, "evidence": {"review_status": "requires_primary_reaudit"},
    }


def fasta_entry(identifier, gene, sequence, assembly="chromosome:TEST:1:1:100:1"):
    return f">{identifier} pep {assembly} gene:{gene} transcript:{identifier}\n{sequence}\n"


def write_fasta(path, text):
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.protein_dir = self.root / "proteins"
        self.protein_dir.mkdir()
        for species in PROTEIN_SPECIES:
            write_fasta(self.protein_dir / f"{species}_pep.fa.gz", "")
        # These must not be opened, even to discover an exclusion sequence.
        for species in ("maize", "soybean"):
            (self.protein_dir / f"{species}_pep.fa.gz").write_bytes(b"not a gzip file")
        self.legacy = self.root / "legacy_records.jsonl"
        self.pretraining = self.root / "pretraining_records.jsonl"
        self.output = self.root / "corpus"
        self.report = self.root / "manifest.json"

    def prepare(self, pretraining, legacy=None, fastas=None):
        write_jsonl(self.pretraining, pretraining)
        write_jsonl(self.legacy, legacy if legacy is not None else pretraining)
        for species, text in (fastas or {}).items():
            write_fasta(self.protein_dir / f"{species}_pep.fa.gz", text)
        return prepare_corpus(self.legacy, self.pretraining, self.protein_dir, self.output, self.report)

    def test_all_isoforms_selection_is_order_independent_and_exact(self):
        entries = [
            fasta_entry("z.isoform", "GENE", "M" + "A" * 18 + "X"),
            fasta_entry("a.isoform", "GENE", "M" + "C" * 18 + "X"),
            fasta_entry("short", "GENE", "MACD"),
            fasta_entry("invalid_long", "GENE", "M" + "X" * 50),
            fasta_entry("invalid_stop", "GENE", "MA*CD"),
            fasta_entry("stop", "STOP", "macd*"),
            fasta_entry("version", "GENE.1", "MYYY"),
            ">NO_GENE.1 pep description:mentions gene:GENE\nMACD\n",
            ">ambiguous pep gene:GENE gene:OTHER\nMACD\n",
        ]
        path = self.protein_dir / "rice_pep.fa.gz"
        write_fasta(path, "".join(entries))
        forward, audit, _, _ = select_proteins(path)
        write_fasta(path, "".join(reversed(entries)))
        backward, _, _, _ = select_proteins(path)
        self.assertEqual(forward, backward)
        winner = forward["GENE"]
        self.assertEqual(winner["protein_id"], "a.isoform")
        self.assertEqual(winner["protein_selection"]["candidate_isoforms"], 5)
        self.assertEqual(winner["protein_selection"]["valid_isoforms"], 3)
        self.assertEqual(winner["protein_sha256"], sha256(winner["protein_sequence"]))
        self.assertEqual(winner["protein_assembly_header"], "chromosome:TEST:1:1:100:1")
        self.assertIn("gene:GENE ", winner["protein_header"])
        self.assertEqual(forward["STOP"]["protein_sequence"], "MACD")
        self.assertEqual(forward["STOP"]["protein_original_length"], 5)
        self.assertEqual(forward["STOP"]["protein_processed_length"], 4)
        self.assertEqual(forward["STOP"]["protein_input_sha256"], sha256("macd*"))
        self.assertIn("GENE.1", forward)
        self.assertEqual(audit["rejected_isoforms"]["missing_gene_field"], 1)
        self.assertEqual(audit["rejected_isoforms"]["ambiguous_or_empty_gene_field"], 1)

    def test_repeated_exact_isoform_id_has_deterministic_fallback(self):
        path = self.protein_dir / "rice_pep.fa.gz"
        entries = [fasta_entry("same", "G", sequence) for sequence in ("MAAA", "MCCC")]
        write_fasta(path, "".join(entries))
        first, _, _, _ = select_proteins(path)
        write_fasta(path, "".join(reversed(entries)))
        second, _, _, _ = select_proteins(path)
        self.assertEqual(first, second)

    def test_normalization_and_quality_boundary(self):
        self.assertEqual(normalize_protein("m" + "a" * 18 + "x*"), ("M" + "A" * 18 + "X", None))
        for raw in ("", "*", "X", "MXXAAAA", "MA*CD", "MACD**", "MA-C", "MABZ"):
            with self.subTest(raw=raw):
                self.assertIsNotNone(normalize_protein(raw)[1])

    def test_exclusions_include_all_heldout_isoforms_and_inline_targets(self):
        original = legacy_row("known")
        held = legacy_row("held", split="test")
        quarantine = legacy_row("quarantined", split="quarantine")
        unknown = legacy_row("unknown_partition", split="future")
        target = legacy_row("target", species="maize", split="test")
        target["protein_sequence"] = "MQQQQ"
        uncovered = legacy_row("no_protein", species="soybean", split="test")
        text = "".join([
            fasta_entry("known.1", "known", "MKKKK"),
            fasta_entry("held.long", "held", "MCCCCCC"),
            fasta_entry("held.short", "held", "MWWW"),
            fasta_entry("q.1", "quarantined", "MEEEE"),
            fasta_entry("u.1", "unknown_partition", "MSSSS"),
            fasta_entry("same.short", "short_copy", "MWWW"),
            fasta_entry("same.target", "target_copy", "MQQQQ"),
            fasta_entry("same.q", "quarantine_copy", "MEEEE"),
            fasta_entry("new.1", "allowed", "MFFFF"),
        ])
        manifest = self.prepare([original], [original, held, quarantine, unknown, target, uncovered], {"rice": text})
        rows = read_rows(self.output / "raw_sequences.jsonl")
        self.assertEqual({r["gene_id"] for r in rows}, {"known", "allowed"})
        self.assertEqual(manifest["enlargement"]["excluded_counts"], {
            "legacy_heldout_or_quarantine_gene": 3,
            "exact_protein_overlaps_excluded_gene": 3,
        })
        self.assertEqual(manifest["exclusion_coverage"]["target_fasta_files_read"], [])
        self.assertEqual(manifest["exclusion_coverage"]["uncovered_genes_by_species"], {"soybean": 1})
        self.assertFalse(manifest["exclusion_coverage"]["complete"])

    def test_preserves_legacy_metadata_but_never_embeddings_or_active_labels(self):
        a = legacy_row("G", split="val", family="F")
        a["protein_embedding"] = [99, 98]
        a["context_features"] = [97]
        b = legacy_row("G.1", sequence="ACAC", split="train")
        c = legacy_row("unsupported", sequence="AGAG", species="sorghum")
        invalid = legacy_row("invalid", sequence="AATT")
        text = fasta_entry("G.2", "G", "M" * 2500) + fasta_entry("bad.1", "invalid", "XXXX")
        manifest = self.prepare([a, b, c, invalid], fastas={"rice": text})
        rows = read_rows(self.output / "paired_legacy.jsonl")
        for before, after in zip([a, b, c, invalid], rows):
            for key in ("record_id", "gene_id", "gene_key", "species", "source", "family_id", "sequence", "split", "original_split", "evidence"):
                self.assertEqual(before[key], after[key])
            self.assertFalse(after["functional_mask"])
            self.assertEqual(after["functional_label"], 0)
            self.assertFalse(after["truncated"])
            self.assertNotIn("protein_embedding", after)
            self.assertNotIn("context_features", after)
        self.assertEqual(rows[0]["protein_processed_length"], 2500)
        self.assertEqual(rows[1]["protein_sequence"], "")
        self.assertFalse(rows[1]["protein_present"])
        self.assertTrue(rows[1]["legacy_protein_present"])
        self.assertEqual(manifest["pairing"]["mismatch_counts"], {
            "no_exact_gene_header_match": 1, "no_authorized_protein_fasta": 1, "no_valid_isoform": 1,
        })
        report_text = self.report.read_text()
        self.assertNotIn(str(self.root), report_text)
        self.assertNotIn("/home/", report_text)
        self.assertEqual(manifest["input_functional_masks_disabled"], 4)
        self.assertEqual(manifest["outputs"]["paired_legacy.jsonl"]["lengths"]["protein_processed_length"]["max"], 2500)

    def test_excluded_gene_hashes_use_all_legacy_rows_regardless_of_order(self):
        original = legacy_row("known")
        held = legacy_row("held", species="sorghum", split="quarantine")
        alternate = {**held, "record_id": "alternate", "split": "train", "protein_sequence": "MACDEF"}
        text = fasta_entry("copy.1", "copy", "MACDEF")
        manifest = self.prepare([original], [alternate, original, held], {"rice": text})
        self.assertEqual(manifest["enlargement"]["added_records"], 0)
        self.assertEqual(manifest["exclusion_coverage"]["unique_exclusion_protein_hashes"], 1)
        self.assertTrue(manifest["exclusion_coverage"]["complete"])
        write_jsonl(self.legacy, [held, original, alternate])
        second = prepare_corpus(self.legacy, self.pretraining, self.protein_dir, self.root / "reverse", self.root / "reverse.json")
        self.assertEqual(manifest["enlargement"], second["enlargement"])

    def test_union_is_transitive_over_gene_rc_protein_and_all_families(self):
        specifications = [
            ("A", "AAAACG", "MACD", "", []),
            ("B", "CCGGAT", "MACD", "", []),
            ("C", "ATCCGG", "MEEE", "F1", []),
            ("D", "ACACAC", "MFFF", "F1", ["F1", "F2"]),
            ("E", "AGAGAG", "MGGG", "F2", []),
            ("E", "ATATAT", "MHHH", "", []),
        ]
        rows = []
        for index, (gene, dna, protein, family, family_ids) in enumerate(specifications):
            row = legacy_row(gene, sequence=dna, family=family, split="val" if index % 2 else "train")
            row.update(record_id=str(index), family_ids=family_ids, pretraining_split=row["split"])
            rows.append(attach_sequences(row, {"protein_sequence": protein, "protein_sha256": sha256(protein), "protein_original_length": len(protein), "protein_processed_length": len(protein)}))
        grouped, audit = assign_components(rows)
        self.assertEqual(audit["components"], 1)
        self.assertEqual(len({r["split"] for r in grouped}), 1)
        self.assertEqual(len({r["split_component_sha256"] for r in grouped}), 1)
        self.assertTrue(corpus_audit(grouped)["split_audit_passed"])
        reversed_grouped, _ = assign_components(list(reversed(rows)))
        self.assertEqual({r["record_id"]: r["split"] for r in grouped}, {r["record_id"]: r["split"] for r in reversed_grouped})
        self.assertEqual(dna_rc_sha256("CCGGAT"), dna_rc_sha256("ATCCGG"))

    def test_empty_dna_does_not_merge_unrelated_protein_only_genes(self):
        rows = []
        for index in range(100):
            row = legacy_row(f"g{index}", sequence="")
            protein = "M" + "A" * index
            rows.append(attach_sequences(row, {"protein_sequence": protein, "protein_sha256": sha256(protein), "protein_original_length": len(protein), "protein_processed_length": len(protein)}))
        grouped, audit = assign_components(rows)
        self.assertEqual(audit["components"], 100)
        self.assertEqual({r["split"] for r in grouped}, {"train", "val"})
        self.assertTrue(all(r["dna_rc_sha256"] is None for r in grouped))

    def test_exact_protein_groups_across_species_without_gene_aliasing(self):
        original = legacy_row("same_id", species="rice")
        blocked = legacy_row("same_id", species="wheat", split="quarantine")
        manifest = self.prepare([original], [original, blocked], {
            "rice": fasta_entry("rice.1", "same_id", "MACDEF"),
            "arabidopsis": fasta_entry("ara.1", "same_id", "MACDEF"),
            "wheat": fasta_entry("wheat.1", "same_id", "MYYYY"),
        })
        rows = read_rows(self.output / "raw_sequences.jsonl")
        self.assertEqual({r["gene_key"] for r in rows}, {"rice|same_id", "arabidopsis|same_id"})
        self.assertEqual(len({r["split"] for r in rows}), 1)
        self.assertEqual(manifest["enlargement"]["excluded_counts"], {"legacy_heldout_or_quarantine_gene": 1})

    def test_enlarged_split_has_no_protein_leakage_and_preserves_input_splits(self):
        a = legacy_row("A", split="train")
        b = legacy_row("B", sequence="CCGGAT", split="val")
        text = "".join(fasta_entry(gene + ".1", gene, "MACDE") for gene in ("A", "B", "new"))
        manifest = self.prepare([a, b], fastas={"rice": text})
        paired = read_rows(self.output / "paired_legacy.jsonl")
        raw = read_rows(self.output / "raw_sequences.jsonl")
        self.assertEqual([r["split"] for r in paired], ["train", "val"])
        self.assertEqual(len(raw), 3)
        self.assertEqual(len({r["split"] for r in raw}), 1)
        self.assertEqual([r["pretraining_split"] for r in raw[:2]], ["train", "val"])
        self.assertEqual(raw[-1]["sequence"], "")
        self.assertEqual(raw[-1]["modality"], "protein")
        self.assertEqual(manifest["outputs"]["paired_legacy.jsonl"]["cross_split_counts"]["protein_sha256"], 1)
        self.assertEqual(manifest["outputs"]["raw_sequences.jsonl"]["cross_split_counts"]["protein_sha256"], 0)
        self.assertEqual(manifest["outputs"]["raw_sequences.jsonl"]["incomplete_family_records"], 3)
        second_output, second_report = self.root / "again", self.root / "again.json"
        prepare_corpus(self.legacy, self.pretraining, self.protein_dir, second_output, second_report)
        for name in ("paired_legacy.jsonl", "raw_sequences.jsonl"):
            self.assertEqual((self.output / name).read_bytes(), (second_output / name).read_bytes())
        self.assertEqual(self.report.read_bytes(), second_report.read_bytes())

    def test_existing_family_is_inherited_without_inventing_one(self):
        original = legacy_row("known", family="F1")
        new1 = legacy_row("new", family="F1")
        new2 = {**new1, "record_id": "second", "family_id": "F2"}
        text = fasta_entry("k.1", "known", "MACD") + fasta_entry("n.1", "new", "MEEE")
        manifest = self.prepare([original], [original, new1, new2], {"rice": text})
        raw = read_rows(self.output / "raw_sequences.jsonl")
        self.assertEqual(raw[1]["family_ids"], ["F1", "F2"])
        self.assertEqual(raw[1]["family_id"], "")
        self.assertEqual(raw[1]["legacy_sources"], ["legacy_source"])
        self.assertEqual(raw[0]["split"], raw[1]["split"])
        self.assertEqual(manifest["legacy_index"]["genes_with_conflicting_family_ids"], 1)

    def test_independent_audit_recomputes_all_split_keys_from_output(self):
        originals = [
            legacy_row("A", sequence="AAAACG", split="train"),
            legacy_row("B", sequence="CCGGAT", split="val", family="F"),
            legacy_row("C", sequence="ATCCGG", split="train"),
            legacy_row("D", sequence="ACACAC", split="val", family="F"),
        ]
        entries = [fasta_entry(gene + ".1", gene, "MACDE") for gene in ("A", "B")]
        entries.extend(fasta_entry(f"extra{i}.1", f"extra{i}", "M" + "A" * i) for i in range(100))
        self.prepare(originals, fastas={"rice": "".join(entries)})
        indexes = defaultdict(lambda: defaultdict(set))
        raw = read_rows(self.output / "raw_sequences.jsonl")
        for row in raw:
            indexes["gene_key"][row["gene_key"]].add(row["split"])
            dna, protein = row["sequence"], row["protein_sequence"]
            if dna:
                reverse = dna.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
                digest = hashlib.sha256(min(dna, reverse).encode()).hexdigest()
                self.assertEqual(row["dna_rc_sha256"], digest)
                indexes["dna_rc"][digest].add(row["split"])
            if protein:
                digest = hashlib.sha256(protein.encode()).hexdigest()
                self.assertEqual(row["protein_sha256"], digest)
                indexes["protein_sha"][digest].add(row["split"])
            for family in set(row.get("family_ids", []) + [row.get("family_id", "")]) - {""}:
                indexes["family"][family].add(row["split"])
        self.assertEqual({r["split"] for r in raw}, {"train", "val"})
        self.assertEqual(set(indexes), {"gene_key", "dna_rc", "protein_sha", "family"})
        for kind, values in indexes.items():
            self.assertTrue(all(len(splits) == 1 for splits in values.values()), kind)
        self.assertEqual(len({r["split"] for r in raw[:4]}), 1)

    def test_gene_identity_mismatch_gates_each_input_without_remapping(self):
        valid = legacy_row("EXACT")
        mismatched = {**valid, "gene_id": "EXACT.1"}
        for pretraining, legacy in (([valid], [mismatched]), ([mismatched], [valid])):
            with self.subTest(pretraining_mismatch=pretraining == [mismatched]):
                with self.assertRaisesRegex(ValueError, "no ID remapping") as caught:
                    self.prepare(pretraining, legacy)
                self.assertIn("rice|EXACT.1", str(caught.exception))
                self.assertFalse(self.output.exists())
                self.assertFalse(self.report.exists())

    def test_existing_destinations_refused_before_reading_inputs(self):
        self.output.mkdir()
        sentinel = self.output / "sentinel"
        sentinel.write_text("keep")
        with patch.object(corpus, "read_legacy_index", side_effect=AssertionError("must not read")):
            with self.assertRaises(FileExistsError):
                prepare_corpus(self.legacy, self.pretraining, self.protein_dir, self.output, self.report)
        self.assertEqual(sentinel.read_text(), "keep")
        self.report.write_text("keep report")
        with self.assertRaises(FileExistsError):
            prepare_corpus(self.legacy, self.pretraining, self.protein_dir, self.root / "new", self.report)
        self.assertEqual(self.report.read_text(), "keep report")

    def test_target_species_rejected_from_pretraining(self):
        for species in ("maize", "soybean"):
            with self.subTest(species=species):
                with self.assertRaisesRegex(ValueError, "Target maize/soybean"):
                    self.prepare([legacy_row("target", species=species)])
                self.assertFalse(self.output.exists())

    def test_report_cannot_collide_with_corpus_paths(self):
        for suffix in ("paired_legacy.jsonl", "raw_sequences.jsonl", "raw_sequences.jsonl/report.json"):
            with self.subTest(suffix=suffix):
                with self.assertRaisesRegex(ValueError, "corpus file"):
                    prepare_corpus(self.legacy, self.pretraining, self.protein_dir, self.output, self.output / suffix)
                self.assertFalse(self.output.exists())

    def test_unparseable_fasta_is_not_silently_used(self):
        path = self.protein_dir / "rice_pep.fa.gz"
        write_fasta(path, "MACDE\n>late pep gene:G\nMACDE\n")
        with self.assertRaisesRegex(ValueError, "before FASTA header"):
            select_proteins(path)

    def test_invalid_pretraining_records_fail_before_outputs(self):
        for changes, error in (({"gene_key": "rice|alias"}, "exactly"), ({"split": "test"}, "train/val"), ({"sequence": ""}, "nonempty"), ({"sequence": "NNNN"}, "observed")):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, error):
                    self.prepare([{**legacy_row("G"), **changes}])
                self.assertFalse(self.output.exists())

    def test_cli_uses_only_tiny_local_fixtures(self):
        write_jsonl(self.pretraining, [legacy_row("known")])
        write_jsonl(self.legacy, [legacy_row("known")])
        script = Path(__file__).resolve().parents[1] / "research/phytoadapt/prepare_corpus.py"
        result = subprocess.run([
            sys.executable, "-I", "-S", "-B", str(script), "--legacy-records", str(self.legacy),
            "--pretraining-records", str(self.pretraining), "--protein-dir", str(self.protein_dir),
            "--output", str(self.output), "--report", str(self.output / "manifest.json"),
        ], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {"paired_legacy.jsonl": 1, "raw_sequences.jsonl": 1})
        self.assertTrue((self.output / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
