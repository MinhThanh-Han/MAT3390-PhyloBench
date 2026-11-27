"""Module M1: Thu thap du lieu trinh tu DNA tu NCBI bang Entrez API (Biopython).

Chuc nang:
- Doc cau hinh 4 gen (MT-CYB, COI, 16S, HBB) va 6 loai tu `config.json`.
- Neu da co `data/lock.json`, dung dung ma Accession da khoa de tai lap 100%.
- Che do online: goi NCBI Entrez API (`efetch`, `esearch`, `elink`, `esummary`)
  de tai file GenBank goc (`.gb`) vao `data/raw/`.
- Che do offline (`--offline`): trich xuat lai 24 trinh tu tu 12 file `.gb`
  da co san trong `data/raw/` ma khong can ket noi mang.
- Kiem tra chat luong (do dai ky vong, %GC, ky tu mo ho IUPAC nhu `N` trong 16S),
  xuat 4 file FASTA (`data/fasta/`), `manifest.tsv`, `lock.json`, `provenance.log`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from Bio import Entrez, SeqIO
except ImportError as exc:  # pragma: no cover
    Entrez = None
    SeqIO = None
    _BIO_IMPORT_ERROR = exc
else:
    _BIO_IMPORT_ERROR = None

SCRIPT_VERSION = "1.0.0"
STRICT_DNA = frozenset("ACGT")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def log_event(log_path: Path, status: str, detail: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{utc_now_iso()}\t{status}\t{detail}\n")


def require_biopython() -> None:
    if Entrez is None or SeqIO is None:
        raise RuntimeError(
            "Chua cai thu vien Biopython. Hay chay: pip install biopython"
        ) from _BIO_IMPORT_ERROR


def fetch_genbank(
    accession: str,
    raw_dir: Path,
    log_path: Path,
    *,
    offline: bool = False,
    refresh_raw: bool = False,
    delay: float = 0.35,
) -> Path:
    """Tai file GenBank (.gb) tu NCBI nuccore (hoac dung ban cache trong data/raw/)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    gb_path = raw_dir / f"{accession}.gb"
    if gb_path.exists() and not refresh_raw:
        return gb_path
    if offline:
        raise FileNotFoundError(
            f"Che do --offline nhung khong tim thay file goc: {gb_path}"
        )

    require_biopython()
    with Entrez.efetch(
        db="nuccore", id=accession, rettype="gbwithparts", retmode="text"
    ) as handle:
        content = handle.read()
    gb_path.write_text(content, encoding="utf-8")
    log_event(log_path, "OK", f"efetch nuccore {accession} gb")
    time.sleep(delay)
    return gb_path


def resolve_nuclear_hbb_accession(
    organism: str,
    human_gene_id: int,
    log_path: Path,
    *,
    delay: float = 0.35,
) -> tuple[str, str, str]:
    """Tim RefSeq mRNA (NM_ uu tien hon XM_) cho gen HBB cua mot loai qua Entrez API."""
    require_biopython()
    queries = [
        f'ortholog_gene_{human_gene_id}[group] AND "{organism}"[Organism]',
        f'HBB[Gene Name] AND "{organism}"[Organism] AND alive[prop]',
    ]
    gene_id = ""
    resolved_by = ""
    for term in queries:
        with Entrez.esearch(db="gene", term=term, retmax=5) as handle:
            res = Entrez.read(handle)
        log_event(log_path, "OK", f"esearch gene term={term}")
        time.sleep(delay)
        if res.get("IdList"):
            gene_id = res["IdList"][0]
            resolved_by = term
            break

    if not gene_id:
        raise RuntimeError(f"Khong tim thay NCBI Gene ID cho HBB cua '{organism}'.")

    with Entrez.elink(
        dbfrom="gene", db="nuccore", id=gene_id, linkname="gene_nuccore_refseqrna"
    ) as handle:
        link_res = Entrez.read(handle)
    log_event(log_path, "OK", f"elink gene->nuccore refseqrna id={gene_id}")
    time.sleep(delay)

    nuc_ids = [
        link["Id"]
        for linkset in link_res
        for db in linkset.get("LinkSetDb", [])
        for link in db.get("Link", [])
    ]
    if not nuc_ids:
        raise RuntimeError(f"Khong tim thay RefSeq RNA cho Gene ID {gene_id} ({organism}).")

    with Entrez.esummary(db="nuccore", id=",".join(nuc_ids[:10])) as handle:
        summaries = Entrez.read(handle)
    log_event(log_path, "OK", f"esummary nuccore n={len(summaries)}")
    time.sleep(delay)

    # Uu tien ban ghi NM_ (da kiem duyet) truoc XM_ (du doan)
    candidates = [s["AccessionVersion"] for s in summaries if "AccessionVersion" in s]
    nm_list = [acc for acc in candidates if acc.startswith("NM_")]
    chosen = nm_list[0] if nm_list else candidates[0]
    return chosen, gene_id, resolved_by


def extract_feature_sequence(
    gb_path: Path, gene_cfg: dict[str, Any]
) -> tuple[str, str, str, str, str]:
    """Trich xuat trinh tu CDS/rRNA phu hop tu file GenBank (.gb)."""
    require_biopython()
    record = SeqIO.read(str(gb_path), "genbank")
    target_type = gene_cfg["feature_type"]
    aliases = {a.upper() for a in gene_cfg.get("gene_aliases", [])}
    products = {p.lower() for p in gene_cfg.get("products", [])}

    for feat in record.features:
        if feat.type != target_type:
            continue
        gene_names = [g.upper() for g in feat.qualifiers.get("gene", [])]
        synonyms = [s.upper() for s in feat.qualifiers.get("gene_synonym", [])]
        prod_names = [p.lower() for p in feat.qualifiers.get("product", [])]

        matched_gene = any(g in aliases for g in gene_names + synonyms)
        matched_prod = any(
            any(target_p in p for target_p in products) for p in prod_names
        )
        if matched_gene or matched_prod:
            seq = str(feat.extract(record.seq)).upper()
            start = int(feat.location.start) + 1
            end = int(feat.location.end)
            strand = "+" if (feat.location.strand or 1) >= 0 else "-"
            loc_str = f"{start}..{end}"
            feat_gene = feat.qualifiers.get("gene", [""])[0]
            feat_prod = feat.qualifiers.get("product", [""])[0]
            return seq, loc_str, strand, feat_gene, feat_prod

    raise ValueError(
        f"Khong tim thay feature {target_type} cho gen trong file {gb_path.name}"
    )


def write_fasta(path: Path, records: list[tuple[str, str]], width: int = 70) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for header, seq in records:
            fh.write(f">{header}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i : i + width] + "\n")


def run_m1(
    config_path: Path,
    out_dir: Path,
    *,
    email: str = "",
    api_key: str | None = None,
    lock_path: Path | None = None,
    offline: bool = False,
    refresh_raw: bool = False,
) -> list[dict[str, Any]]:
    """Chay toan bo quy trinh M1: tai/doc .gb -> trich FASTA -> kiem tra -> xuat manifest."""
    require_biopython()
    if not offline:
        if not email or "@" not in email:
            raise ValueError("Can truyen --email hop le khi tai du lieu tu NCBI Entrez.")
        Entrez.email = email
        if api_key:
            Entrez.api_key = api_key

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    raw_dir = out_dir / "raw"
    fasta_dir = out_dir / "fasta"
    log_path = out_dir / "provenance.log"
    default_lock = lock_path or (out_dir / "lock.json")

    lock_data: dict[str, Any] = (
        json.loads(default_lock.read_text(encoding="utf-8"))
        if default_lock.exists()
        else {"genes": {}}
    )

    log_event(log_path, "START", f"fetch_ncbi v{SCRIPT_VERSION} offline={offline}")
    manifest_rows: list[dict[str, Any]] = []
    new_lock_genes: dict[str, dict[str, dict[str, str]]] = {}
    warning_count = 0

    for gene_name, gene_cfg in cfg["genes"].items():
        fasta_records: list[tuple[str, str]] = []
        new_lock_genes[gene_name] = {}
        min_len, max_len = gene_cfg["expected_length"]

        for taxon in cfg["taxa"]:
            label = taxon["label"]
            organism = taxon["organism"]
            role = taxon["role"]
            source_type = gene_cfg["source"]

            locked_entry = lock_data.get("genes", {}).get(gene_name, {}).get(label)
            if locked_entry and locked_entry.get("accession"):
                accession = locked_entry["accession"]
                gene_id = locked_entry.get("gene_id", "")
                resolved_by = "lock.json"
            elif source_type == "mito":
                accession = taxon["mito_accession"]
                gene_id = ""
                resolved_by = "config.json mito_accession"
            else:
                if offline:
                    raise RuntimeError(
                        f"Che do --offline can co san accession trong lock.json cho {gene_name}/{label}."
                    )
                accession, gene_id, resolved_by = resolve_nuclear_hbb_accession(
                    organism, gene_cfg["human_gene_id"], log_path
                )

            gb_path = fetch_genbank(
                accession, raw_dir, log_path, offline=offline, refresh_raw=refresh_raw
            )
            seq, loc_str, strand, feat_gene, feat_prod = extract_feature_sequence(
                gb_path, gene_cfg
            )

            seq_len = len(seq)
            gc = round((seq.count("G") + seq.count("C")) / seq_len, 4) if seq_len else 0.0
            n_ambig = sum(1 for ch in seq if ch not in STRICT_DNA)

            warnings: list[str] = []
            if n_ambig > 0:
                warnings.append(f"{n_ambig} ky tu khong phai A/C/G/T")
            if not (min_len <= seq_len <= max_len):
                warnings.append(f"do dai {seq_len} ngoai [{min_len}, {max_len}]")
            warn_str = "; ".join(warnings)
            if warn_str:
                warning_count += 1

            header = f"{label} {accession}:{loc_str}({strand}) {gene_name} [{organism}]"
            fasta_records.append((header, seq))
            new_lock_genes[gene_name][label] = {"accession": accession, "gene_id": gene_id}

            manifest_rows.append(
                {
                    "gene": gene_name,
                    "label": label,
                    "organism": organism,
                    "role": role,
                    "accession": accession,
                    "source_type": source_type,
                    "feature_type": gene_cfg["feature_type"],
                    "location": loc_str,
                    "strand": strand,
                    "length": seq_len,
                    "gc": gc,
                    "n_ambiguous": n_ambig,
                    "warnings": warn_str,
                    "seq_sha256": sha256_text(seq),
                    "raw_file": f"raw/{accession}.gb",
                    "raw_sha256": sha256_file(gb_path),
                    "ncbi_gene_id": gene_id,
                    "resolved_by": resolved_by,
                    "feature_gene": feat_gene,
                    "feature_product": feat_prod,
                    "retrieved_utc": utc_now_iso(),
                }
            )
            print(
                f"[{gene_name:<6}] {label:<8}  {accession:<14}  "
                f"{loc_str}({strand})  {seq_len:4d} bp  GC={gc:.3f}"
                + (f"  CANH BAO: {warn_str}" if warn_str else "")
            )

        write_fasta(fasta_dir / f"{gene_name}.fasta", fasta_records)

    # Ghi lock.json (neu chua co)
    if not default_lock.exists():
        default_lock.write_text(
            json.dumps(
                {
                    "genes": new_lock_genes,
                    "created_utc": utc_now_iso(),
                    "script_version": SCRIPT_VERSION,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Ghi manifest.tsv
    tsv_path = out_dir / "manifest.tsv"
    if manifest_rows:
        with tsv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(manifest_rows)

    log_event(log_path, "END", f"{len(manifest_rows)} chuoi, {warning_count} canh bao")
    print(f"\nHoan tat M1: {len(manifest_rows)} chuoi -> {fasta_dir} ({warning_count} canh bao).")
    return manifest_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module M1: Tai & trich xuat 4 gen x 6 loai tu NCBI Entrez API."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("data_M1_tinsinh/config.json"),
        help="Duong dan file config.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data_M1_tinsinh/data"),
        help="Thu muc luu raw/, fasta/, lock.json, manifest.tsv.",
    )
    parser.add_argument("--email", default="", help="Email bat buoc khi goi NCBI Entrez API.")
    parser.add_argument("--api-key", default=None, help="NCBI API key (tuy chon).")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Trich xuat lai tu data/raw/*.gb ma khong goi mang.",
    )
    parser.add_argument(
        "--refresh-raw",
        action="store_true",
        help="Tai de lai file .gb tu NCBI ke ca khi da co trong data/raw/.",
    )
    args = parser.parse_args()

    run_m1(
        config_path=args.config,
        out_dir=args.out,
        email=args.email,
        api_key=args.api_key,
        offline=args.offline,
        refresh_raw=args.refresh_raw,
    )


if __name__ == "__main__":
    main()
