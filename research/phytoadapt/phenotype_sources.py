"""Acquire pinned RAP-DB catalogues and audit phenotype leads, never training labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import socket
from tempfile import NamedTemporaryFile
import time
from urllib.request import HTTPRedirectHandler, build_opener


RESEARCH = Path(__file__).resolve().parents[1]
STAGE = RESEARCH / "data" / "phenotype_sources"
REPORT = RESEARCH / "reports" / "phenotype_sources.json"
BASE = "https://rapdb.dna.naro.go.jp"
SNAPSHOTS = {
    "agri_genes": (1397267, "798b0766be73e63918ad75f788df101a82978a8b581df51b69cbda70cc9bd84a"),
    "curated_genes": (7230266, "029b3a2ab2737e801046daf6735f81b8e1ea813f28407f011eabeea4faf40b01"),
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Unexpected redirect from RAP-DB")


def source_url(name):
    if name not in SNAPSHOTS:
        raise ValueError("Unknown catalogue")
    return f"{BASE}/{name}/{name}.json"


def download(name):
    if socket.gethostname().split(".")[0] != "ln02":
        raise RuntimeError("Downloads restricted to ln02")
    url = source_url(name)
    size, _ = SNAPSHOTS[name]
    deadline = time.monotonic() + 60
    with build_opener(NoRedirect()).open(url, timeout=25) as response:
        if response.status != 200 or response.geturl() != url:
            raise ValueError("Unexpected RAP-DB response")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != size:
            raise ValueError("Unexpected Content-Length")
        data = bytearray()
        while len(data) <= size:
            chunk = response.read1(min(65536, size + 1 - len(data)))
            if time.monotonic() > deadline:
                raise TimeoutError("RAP-DB read deadline exceeded")
            if not chunk:
                break
            data.extend(chunk)
        return data


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def snapshot(name, fetch=False):
    size, digest = SNAPSHOTS[name]
    path = STAGE / f"{name}.json"
    cached = path.exists()
    if cached:
        with path.open("rb") as stream:
            data = stream.read(size + 1)
    elif fetch:
        data = download(name)
    else:
        raise FileNotFoundError(f"Missing {name}; use --fetch on ln02")
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: snapshot mismatch; review the release before changing pins")
    rows = json.loads(data)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty catalogue")
    if not cached:
        atomic_write(path, data)
    metadata = {
        "url": source_url(name), "bytes": size, "sha256": digest,
        "staged_mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }
    return rows, metadata


LOCUS = re.compile(r"Os(?:0[1-9]|1[0-2])g[0-9]{7}")
TERMS = {
    "salt": {"TO:0006001", "TO:0000429"},
    "drought": {"TO:0000276", "TO:0000188", "TO:0000458"},
    "heat": {"TO:0000259"},
    "cold": {"TO:0000303"},
    "submergence": {"TO:0000524", "TO:0000286", "TO:0000512"},
}
TITLE = {
    "salt": r"\b(?:salt|salinity|NaCl)\b",
    "drought": r"\b(?:drought|water deficit)\b",
    "heat": r"\b(?:heat|high temperature|thermotolerance)\b",
    "cold": r"\b(?:cold|chilling|low temperature)\b",
    "submergence": r"\b(?:submergence|submerged)\b",
}
AGRI_LABELS = {
    "salt": "塩", "drought": "乾燥", "cold": "低温", "heat": "高温", "submergence": "浸水",
}
# Manually checked publications only. Never infer a paper's experiments from the catalogue.
CHECKS = {
    "40546069": ("10.1111/ppl.70327", "salt", "Fig. 2C-H and methods; OE construct discrepancy"),
    "40953751": ("10.1016/j.plantsci.2025.112772", "drought", "abstract; first online 2025"),
    "39913286": ("10.1016/j.celrep.2025.115271", "heat", "abstract; multiple genes and backgrounds"),
}


def citation(key, ref):
    """Check ID, type, link and bibliographic metadata together, not online resolution."""
    if not isinstance(ref, dict) or not isinstance(ref.get("title"), str) or not ref["title"].strip():
        return None
    year = str(ref.get("pubDateYear"))
    if not re.fullmatch(r"(?:19|20)[0-9]{2}", year):
        return None
    kind, url = ref.get("literatureType"), ref.get("linkTo")
    if kind == "PubMed" and re.fullmatch(r"[1-9][0-9]{0,7}", key):
        if url == "http://www.ncbi.nlm.nih.gov/pubmed/" + key:
            return "PMID:" + key
    if kind == "DOI" and re.fullmatch(r"DOI:10\.[0-9]{4,9}/\S+", key):
        if url == "https://dx.doi.org/" + key:
            return "DOI:" + key[4:].lower()
    return None


def audit(rows):
    counts = Counter()
    tiers = Counter()
    loci, transcripts, fingerprints, pairs = set(), set(), set(), set()
    years = defaultdict(set)
    subjects = defaultdict(set)
    signals = {s: {"to": set(), "title": set()} for s in TERMS}
    agri = {s: defaultdict(set) for s in TERMS}
    for row in rows:
        locus, tx = row["locus"], row["transcript"]
        if not LOCUS.fullmatch(locus) or not re.fullmatch(locus.replace("g", "t") + "-[0-9]{2}", tx):
            raise ValueError("Invalid or discordant RAP locus/transcript")
        loci.add(locus)
        transcripts.add(tx)
        fingerprints.add(hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest())
        counts["missing_symbol_rows"] += not row["gene_symbols"]
        tags, refs = row["to"], row["references"]
        # The export uses empty strings as well as empty containers.
        if tags == "":
            tags = []
        if refs == "":
            refs = {}
        if not isinstance(tags, list) or not isinstance(refs, dict):
            raise ValueError("Unexpected annotation schema")
        term_ids = set()
        for tag in tags:
            match = re.fullmatch(r"(TO:[0-9]{7}) - .+", tag)
            if not match:
                counts["malformed_to_entries"] += 1
                continue
            counts["duplicate_to_entries_in_row"] += match[1] in term_ids
            term_ids.add(match[1])
        by_to = {s for s, ids in TERMS.items() if ids & term_ids}
        for s in by_to:
            signals[s]["to"].add(locus)
        counts["empty_reference_rows"] += not refs
        ids, by_title = set(), set()
        for key, ref in refs.items():
            evidence = citation(key, ref)
            if not evidence:
                counts["null_citations" if ref is None else "unsupported_or_invalid_citations"] += 1
                continue
            counts["valid_citation_occurrences"] += 1
            ids.add(evidence)
            pairs.add((locus, evidence))
            subjects[evidence].add(locus)
            years[str(ref["pubDateYear"])].add(evidence)
            for s, pattern in TITLE.items():
                if re.search(pattern, ref["title"], re.I):
                    by_title.add(s)
                    signals[s]["title"].add(locus)
        # A series of unpaired references and traits is not a set of experiments.
        counts["multi_citation_rows"] += len(ids) > 1
        counts["multi_stress_to_rows"] += len(by_to) > 1
        if "traits" in row:
            labels = {t.strip() for t in row["traits"].split(";")}
            for s, label in AGRI_LABELS.items():
                if f"ストレス応答（{label}）" in labels:
                    agri[s]["response"].add(locus)
                if f"ストレス耐性（{label}）" not in labels:
                    continue
                agri[s]["tolerance"].add(locus)
                if ids:
                    agri[s]["with_citation"].add(locus)
                if s in by_title:
                    agri[s]["with_title"].add(locus)
                if s in by_to:
                    agri[s]["with_to"].add(locus)
                if s in by_title & by_to:
                    agri[s]["with_both"].add(locus)
        if not ids:
            tiers["no_usable_citation"] += 1
        elif by_title & by_to:
            tiers["same_stress_title_and_to"] += 1
        elif by_title or by_to:
            tiers["other_stress_lead"] += 1
        else:
            tiers["citation_without_target_signal"] += 1
    result = {
        "rows": len(rows), "unique_loci": len(loci), "unique_transcripts": len(transcripts),
        "exact_duplicate_rows": len(rows) - len(fingerprints),
        "additional_rows_per_locus_total": len(rows) - len(loci),
        "unique_citation_ids": len(subjects),
        "unique_pmids": sum(k.startswith("PMID:") for k in subjects),
        "unique_dois": sum(k.startswith("DOI:") for k in subjects),
        "multi_locus_citation_ids": sum(len(v) > 1 for v in subjects.values()),
        "citation_ids_by_selected_issue_year": {y: len(years[y]) for y in ("2025", "2026")},
        "unique_locus_citation_pairs": len(pairs),
        "repeated_locus_citation_occurrences": counts["valid_citation_occurrences"] - len(pairs),
        "screening_tiers_rows": dict(tiers),
        "stress_loci": {
            s: {"to_only": len(v["to"] - v["title"]), "title_only": len(v["title"] - v["to"]),
                "both": len(v["to"] & v["title"])} for s, v in signals.items()
        },
        **counts,
    }
    if any(agri.values()):
        result["agri_label_loci"] = {
            s: {k: len(v[k]) for k in ("response", "tolerance", "with_citation", "with_title",
                                        "with_to", "with_both")} for s, v in agri.items()
        }
        result["distinct_tolerance_loci"] = len(set.union(*(v["tolerance"] for v in agri.values())))
    return result, loci, pairs


def prior_overlap(loci):
    path = RESEARCH / "data/public/funricegenes/geneInfo.table.txt"
    if not path.is_file():
        return {"status": "not_available"}
    with path.open("rb") as f:
        data = f.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("Unexpected prior catalogue size")
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t")
    prior = {r["RAPdb"].strip() for r in rows}
    valid = {k for k in prior if LOCUS.fullmatch(k)}
    return {"status": "exact_RAPdb_only", "sha256": hashlib.sha256(data).hexdigest(),
            "prior_unique_loci": len(valid), "shared_loci": len(valid & loci)}


def build_report(fetch=False):
    sources, loci, pairs = {}, [], []
    for name in SNAPSHOTS:
        rows, metadata = snapshot(name, fetch)
        summary, genes, links = audit(rows)
        sources[name] = {**metadata, **summary}
        loci.append(genes)
        pairs.append(links)
    union = set.union(*loci)
    links = set.union(*pairs)
    checks = []
    for pmid, (doi, stress, scope) in CHECKS.items():
        hits = {gene for gene, ref in links if ref == "PMID:" + pmid}
        if not hits:
            raise ValueError("Missing spot-check reference")
        checks.append({"pmid": pmid, "doi": doi, "stress": stress,
                       "review_scope": scope, "catalogue_loci": len(hits)})
    return {
        "database": "RAP-DB", "reference": "Oryza sativa Nipponbare IRGSP-1.0",
        "database_doi": "10.1186/s12284-026-00924-6",
        "manual_publication_checks": checks,
        "redistribution": "Aggregate audit only; database redistribution rights not assumed.",
        "sources": sources,
        "unique_loci": len(union), "shared_loci": len(set.intersection(*loci)),
        "shared_locus_citation_pairs": len(set.intersection(*pairs)),
        "unique_locus_citation_pairs": len(links),
        "unique_citation_ids": len({ref for _, ref in links}),
        "prior_funricegenes": prior_overlap(union),
        "trait_ontology_screen": {s: sorted(ids) for s, ids in TERMS.items()},
        "interpretation": "Review leads only. TO and title co-occurrence does not assign a trait to a paper. "
                          "IDs are structurally checked, not exhaustively resolved or merged across namespaces.",
        "admitted": {"T1": 0, "T2": 0, "tested_null": 0, "training": False, "independent_test": False},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned files on ln02 only")
    report = build_report(parser.parse_args().fetch)
    atomic_write(REPORT, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
