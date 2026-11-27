"""Module M2: Giong hang da trinh tu (MSA), doc/ghi FASTA va xu ly gap / ky tu mo ho N."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .interfaces import MSA

STRICT_DNA = frozenset("ACGT")
IUPAC_AMBIGUOUS = frozenset("NRYSWKMBDHV")
GAP_CHARS = frozenset("-")
VALID_MSA_CHARS = STRICT_DNA | IUPAC_AMBIGUOUS | GAP_CHARS
DEFAULT_GENES = ("MT-CYB", "COI", "16S", "HBB")


def read_fasta_records(path: str | Path) -> tuple[list[str], list[str]]:
    """Doc file FASTA, giu nguyen thu tu loai, chuan hoa chu in hoa."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Khong tim thay file FASTA: {p}")

    labels: list[str] = []
    seqs: list[list[str]] = []
    seen: set[str] = set()

    with p.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                label = line[1:].split()[0]
                if not label:
                    raise ValueError(f"Header FASTA rong trong file {p}")
                if label in seen:
                    raise ValueError(f"Trung ten loai '{label}' trong file {p}")
                seen.add(label)
                labels.append(label)
                seqs.append([])
            else:
                if not labels:
                    raise ValueError(f"Noi dung FASTA khong co header '>' trong {p}")
                seqs[-1].append(line.upper())

    if not labels:
        raise ValueError(f"File FASTA rong: {p}")

    return labels, ["".join(chunks) for chunks in seqs]


def write_fasta_records(
    path: str | Path, labels: list[str], sequences: list[str], line_width: int = 70
) -> Path:
    """Ghi danh sach (label, sequence) ra file FASTA."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for label, seq in zip(labels, sequences):
            fh.write(f">{label}\n")
            for i in range(0, len(seq), line_width):
                fh.write(seq[i : i + line_width] + "\n")
    return p


def validate_msa(labels: list[str], sequences: list[str], gene: str = "") -> MSA:
    """Kiem tra tinh hop le cua MSA: cung do dai, khong chua ky tu phi sinh hoc."""
    if len(labels) != len(sequences) or not labels:
        raise ValueError("Danh sach nhan va trinh tu khong hop le hoac rong.")

    lengths = {len(s) for s in sequences}
    if len(lengths) != 1:
        detail = ", ".join(f"{lb}:{len(s)}" for lb, s in zip(labels, sequences))
        raise ValueError(f"Trinh tu MSA lech do dai ({detail}). Hay chay MSA truoc.")

    aln_len = next(iter(lengths))
    if aln_len == 0:
        raise ValueError("Trinh tu MSA co do dai bang 0.")

    for lb, seq in zip(labels, sequences):
        invalid = sorted(set(seq) - VALID_MSA_CHARS)
        if invalid:
            raise ValueError(
                f"Ky tu khong hop le {invalid} trong trinh tu '{lb}' (gen '{gene}')."
            )

    return MSA(gene=gene, labels=list(labels), sequences=list(sequences))


def read_msa(path: str | Path, gene: str | None = None) -> MSA:
    """Doc va kiem dinh file FASTA da giong hang."""
    p = Path(path)
    labels, sequences = read_fasta_records(p)
    gene_name = gene if gene is not None else p.stem
    return validate_msa(labels, sequences, gene=gene_name)


def complete_deletion(msa: MSA) -> MSA:
    """Bo toan bo cot co chua gap ('-') hoac ky tu mo ho IUPAC (vd: 'N')."""
    keep_cols = [
        col
        for col in range(msa.length)
        if all(seq[col] in STRICT_DNA for seq in msa.sequences)
    ]
    if not keep_cols:
        raise ValueError(
            f"Complete deletion loai bo toan bo cot cua gen '{msa.gene}'."
        )
    filtered = ["".join(seq[c] for c in keep_cols) for seq in msa.sequences]
    return MSA(gene=msa.gene, labels=list(msa.labels), sequences=filtered)


def pairwise_deletion(seq_a: str, seq_b: str) -> tuple[str, str]:
    """Chi giu lai cac cot ma CA HAI trinh tu deu thuoc A/C/G/T (bo gap va N)."""
    if len(seq_a) != len(seq_b):
        raise ValueError(f"Hai trinh tu lech do dai: {len(seq_a)} vs {len(seq_b)}")
    kept_a: list[str] = []
    kept_b: list[str] = []
    for ca, cb in zip(seq_a, seq_b):
        if ca in STRICT_DNA and cb in STRICT_DNA:
            kept_a.append(ca)
            kept_b.append(cb)
    return "".join(kept_a), "".join(kept_b)


def summarize_msa(msa: MSA) -> dict[str, Any]:
    """Thong ke chat luong MSA: so cot giu lai, ty le gap, vi tri ky tu mo ho N."""
    n = msa.n_taxa
    L = msa.length
    total_cells = n * L

    total_gaps = sum(seq.count("-") for seq in msa.sequences)
    cols_with_gap = sum(
        1 for c in range(L) if any(seq[c] == "-" for seq in msa.sequences)
    )
    cols_with_ambig = sum(
        1 for c in range(L) if any(seq[c] in IUPAC_AMBIGUOUS for seq in msa.sequences)
    )
    complete_cols = sum(
        1 for c in range(L) if all(seq[c] in STRICT_DNA for seq in msa.sequences)
    )

    ambiguous_sites: list[dict[str, Any]] = []
    for lb, seq in zip(msa.labels, msa.sequences):
        for idx, ch in enumerate(seq):
            if ch in IUPAC_AMBIGUOUS:
                ambiguous_sites.append({"label": lb, "col_1based": idx + 1, "char": ch})

    pair_lengths = [
        len(pairwise_deletion(msa.sequences[i], msa.sequences[j])[0])
        for i in range(n)
        for j in range(i + 1, n)
    ]

    return {
        "gene": msa.gene,
        "n_taxa": n,
        "aligned_length": L,
        "complete_deletion_cols": complete_cols,
        "complete_retained_pct": round(100.0 * complete_cols / L, 2) if L else 0.0,
        "cols_with_gap": cols_with_gap,
        "cols_with_ambiguous": cols_with_ambig,
        "total_gaps": total_gaps,
        "gap_pct": round(100.0 * total_gaps / total_cells, 3) if total_cells else 0.0,
        "pairwise_min_cols": min(pair_lengths) if pair_lengths else 0,
        "pairwise_max_cols": max(pair_lengths) if pair_lengths else 0,
        "ambiguous_sites": ambiguous_sites,
    }


def find_msa_executable(tool: str = "auto") -> tuple[str, str]:
    """Tim cong cu MSA (uu tien tools/muscle.exe -> PATH: muscle, mafft, clustalo)."""
    local_muscle = Path(__file__).resolve().parent.parent / "tools" / "muscle.exe"
    if tool in ("auto", "muscle") and local_muscle.exists():
        return "muscle", str(local_muscle)

    candidates = ("muscle", "mafft", "clustalo") if tool == "auto" else (tool,)
    for name in candidates:
        found = shutil.which(name)
        if found:
            return name, found

    raise FileNotFoundError(
        "Khong tim thay cong cu MSA (tools/muscle.exe hoac muscle/mafft/clustalo trong PATH)."
    )


def run_external_msa(
    input_fasta: str | Path,
    output_fasta: str | Path,
    tool: str = "auto",
) -> Path:
    """Chay cong cu MSA ngoai (MUSCLE/MAFFT/ClustalO) va giu dung thu tu loai goc."""
    in_path = Path(input_fasta)
    out_path = Path(output_fasta)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    orig_labels, _ = read_fasta_records(in_path)
    tool_name, exe_path = find_msa_executable(tool)

    if tool_name == "mafft":
        proc = subprocess.run(
            [exe_path, "--auto", "--quiet", str(in_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_path.write_text(proc.stdout, encoding="utf-8")
    elif tool_name == "muscle":
        ver = subprocess.run([exe_path, "-version"], capture_output=True, text=True)
        ver_text = (ver.stdout + ver.stderr).lower()
        if "muscle 5" in ver_text or "v5" in ver_text:
            cmd = [exe_path, "-align", str(in_path), "-output", str(out_path)]
        else:
            cmd = [exe_path, "-in", str(in_path), "-out", str(out_path)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    elif tool_name == "clustalo":
        subprocess.run(
            [exe_path, "-i", str(in_path), "-o", str(out_path), "--force"],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        raise ValueError(f"Cong cu MSA khong duoc ho tro: {tool_name}")

    aln_labels, aln_seqs = read_fasta_records(out_path)
    seq_map = dict(zip(aln_labels, aln_seqs))
    ordered_seqs = [seq_map[lb] for lb in orig_labels]
    validate_msa(orig_labels, ordered_seqs, gene=in_path.stem)
    write_fasta_records(out_path, orig_labels, ordered_seqs)
    return out_path


def run_m2(
    fasta_dir: Path,
    msa_dir: Path,
    *,
    genes: tuple[str, ...] = DEFAULT_GENES,
    tool: str = "auto",
    skip_align: bool = False,
) -> list[dict[str, Any]]:
    """Chay toan bo quy trinh M2: giong hang 4 gen -> thong ke gap/N -> luu bao cao."""
    if not skip_align:
        tool_name, exe_path = find_msa_executable(tool)
        print(f"[M2] Giong hang {len(genes)} gen bang {tool_name} ({exe_path})...")
        for gene in genes:
            in_fa = fasta_dir / f"{gene}.fasta"
            out_fa = msa_dir / f"{gene}.fasta"
            run_external_msa(in_fa, out_fa, tool=tool_name)
            print(f"  OK: {in_fa.name} -> {out_fa}")

    rows: list[dict[str, Any]] = []
    print("\n[M2] Thong ke chat luong MSA:")
    header = (
        f"{'Gene':<8} {'Taxa':>4} {'Aligned':>8} {'Complete':>9} "
        f"{'Retain%':>8} {'GapCols':>8} {'Gap%':>7} {'PairMin':>8} {'PairMax':>8} {'Ambig':>6}"
    )
    print(header)
    print("-" * len(header))

    for gene in genes:
        msa = read_msa(msa_dir / f"{gene}.fasta", gene=gene)
        info = summarize_msa(msa)
        rows.append(info)
        print(
            f"{info['gene']:<8} {info['n_taxa']:>4} {info['aligned_length']:>8} "
            f"{info['complete_deletion_cols']:>9} {info['complete_retained_pct']:>7.2f}% "
            f"{info['cols_with_gap']:>8} {info['gap_pct']:>6.3f}% "
            f"{info['pairwise_min_cols']:>8} {info['pairwise_max_cols']:>8} "
            f"{len(info['ambiguous_sites']):>6}"
        )
        for site in info["ambiguous_sites"]:
            print(f"   -> Ky tu mo ho: {site['label']} cot {site['col_1based']} = '{site['char']}'")

    (msa_dir / "msa_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tsv_fields = [
        "gene",
        "n_taxa",
        "aligned_length",
        "complete_deletion_cols",
        "complete_retained_pct",
        "cols_with_gap",
        "cols_with_ambiguous",
        "total_gaps",
        "gap_pct",
        "pairwise_min_cols",
        "pairwise_max_cols",
    ]
    with (msa_dir / "msa_summary.tsv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=tsv_fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nHoan tat M2: da luu ket qua va bao cao tai {msa_dir}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module M2: Giong hang đa trinh tu (MSA) va thong ke gap/N."
    )
    parser.add_argument(
        "--fasta-dir",
        type=Path,
        default=Path("data_M1_tinsinh/data/fasta"),
        help="Thu muc chua 4 file FASTA dau vao tu M1.",
    )
    parser.add_argument(
        "--msa-dir",
        type=Path,
        default=Path("data_M1_tinsinh/data/msa"),
        help="Thu muc luu 4 file FASTA da giong hang.",
    )
    parser.add_argument(
        "--tool",
        default="auto",
        choices=["auto", "muscle", "mafft", "clustalo"],
        help="Cong cu MSA ngoai (mac dinh: auto).",
    )
    parser.add_argument(
        "--skip-align",
        action="store_true",
        help="Chi doc va thong ke cac file MSA da co san.",
    )
    args = parser.parse_args()
    run_m2(args.fasta_dir, args.msa_dir, tool=args.tool, skip_align=args.skip_align)


if __name__ == "__main__":
    main()
