"""Module M3: Ma tran khoang cach tien hoa p-distance, JC69 (Jukes-Cantor 1969), K2P (Kimura 1980).

in : MSA da giong hang tu M2 (data_M1_tinsinh/data/msa/<GEN>.fasta).
out  : DistanceMatrix (src/interfaces.py) cho tung to hop gen x mo hinh x che do gap.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

from .interfaces import MSA, DistanceMatrix
from .msa_io import DEFAULT_GENES, STRICT_DNA, complete_deletion, pairwise_deletion, read_msa

MODELS = ("p", "jc69", "k2p")
GAP_MODES = ("complete", "pairwise")
PURINES = frozenset("AG")
PYRIMIDINES = frozenset("CT")

# 1. Dem so vi tri khac nhau giua 2 trinh tu (da loai gap/N)
def compare_sites(seq_a: str, seq_b: str) -> dict[str, int]:
    """Dem L, n_d, so transition (n_ts) va transversion (n_tv) giua 2 trinh tu.

    Hai trinh tu phai cung do dai va CHI chua A/C/G/T, tuc la da qua
    complete_deletion hoac pairwise_deletion.
    """
    if len(seq_a) != len(seq_b):
        raise ValueError(f"Hai trinh tu lech do dai: {len(seq_a)} vs {len(seq_b)}")
    L = len(seq_a)
    if L == 0:
        raise ValueError("L = 0: khong con vi tri nao de so sanh sau khi loai gap/N.")

    n_ts = n_tv = 0
    for a, b in zip(seq_a, seq_b):
        if a not in STRICT_DNA or b not in STRICT_DNA:
            raise ValueError(
                f"Ky tu '{a}'/'{b}' khong thuoc A/C/G/T. Hay xu ly gap/N truoc "
                "(complete_deletion hoac pairwise_deletion)."
            )
        if a == b:
            continue
        if (a in PURINES and b in PURINES) or (a in PYRIMIDINES and b in PYRIMIDINES):
            n_ts += 1  #  A<->G hoac C<->T
        else:
            n_tv += 1  #  purine <-> pyrimidine
    return {"L": L, "n_diff": n_ts + n_tv, "n_ts": n_ts, "n_tv": n_tv}



# 2. Ba mo hinh khoang cach (tinh tu ti le)
def p_distance_from_counts(n_diff: int, L: int) -> float:
    if L <= 0:
        raise ValueError("L = 0: khong the tinh p-distance.")
    return n_diff / L


def jc69_from_p(p: float) -> float:
    """Jukes-Cantor 1969: D = -3/4 ln(1 - 4p/3)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p phai nam trong [0, 1], nhan duoc {p}.")
    if p >= 0.75:
        raise ValueError(
            f"JC69 bao hoa dot bien: p = {p:.4f} >= 0.75 (doi so logarit 1 - 4p/3 khong duong)."
        )
    if p == 0.0:
        return 0.0
    return -0.75 * math.log(1.0 - 4.0 * p / 3.0)


def k2p_from_PQ(P: float, Q: float) -> float:
    """Kimura 2-Parameter 1980: D = -1/2 ln(1 - 2P - Q) - 1/4 ln(1 - 2Q)."""
    if P < 0 or Q < 0 or P + Q > 1:
        raise ValueError(f"Ti le khong hop le: P = {P}, Q = {Q}.")
    a = 1.0 - 2.0 * P - Q
    b = 1.0 - 2.0 * Q
    if a <= 0:
        raise ValueError(f"K2P bao hoa dot bien: 1 - 2P - Q = {a:.4f} <= 0 (P = {P:.4f}, Q = {Q:.4f}).")
    if b <= 0:
        raise ValueError(f"K2P bao hoa dot bien: 1 - 2Q = {b:.4f} <= 0 (Q = {Q:.4f}).")
    if P == 0.0 and Q == 0.0:
        return 0.0
    return -0.5 * math.log(a) - 0.25 * math.log(b)


def distance_from_counts(counts: dict[str, int], model: str) -> float:
    """Tinh khoang cach theo mo hinh tu ket qua compare_sites."""
    model = _check_model(model)
    L = counts["L"]
    if model == "p":
        return p_distance_from_counts(counts["n_diff"], L)
    if model == "jc69":
        return jc69_from_p(p_distance_from_counts(counts["n_diff"], L))
    return k2p_from_PQ(counts["n_ts"] / L, counts["n_tv"] / L)


def pair_distance(seq_a: str, seq_b: str, model: str = "k2p") -> float:
    """Khoang cach giua 2 trinh tu da loai gap/N."""
    return distance_from_counts(compare_sites(seq_a, seq_b), model)

# 3. Ma tran khoang cach cho ca MSA
def _check_model(model: str) -> str:
    m = str(model).strip().lower()
    if m not in MODELS:
        raise ValueError(f"Mo hinh '{model}' khong ho tro. Chon mot trong {MODELS}.")
    return m


def _check_gap_mode(gap_mode: str) -> str:
    g = str(gap_mode).strip().lower()
    if g not in GAP_MODES:
        raise ValueError(f"Che do gap '{gap_mode}' khong ho tro. Chon mot trong {GAP_MODES}.")
    return g


def pairwise_stats(msa: MSA, gap_mode: str = "complete") -> list[dict[str, Any]]:
    """Bang thong ke tung cap loai: L, n_d, n_ts, n_tv, p, P, Q (dung cho bao cao va debug)."""
    gap_mode = _check_gap_mode(gap_mode)
    work = complete_deletion(msa) if gap_mode == "complete" else msa
    rows: list[dict[str, Any]] = []
    n = work.n_taxa
    for i in range(n):
        for j in range(i + 1, n):
            a, b = work.sequences[i], work.sequences[j]
            if gap_mode == "pairwise":
                a, b = pairwise_deletion(a, b)
            c = compare_sites(a, b)
            rows.append({
                "taxon_i": work.labels[i],
                "taxon_j": work.labels[j],
                **c,
                "p": c["n_diff"] / c["L"],
                "P": c["n_ts"] / c["L"],
                "Q": c["n_tv"] / c["L"],
            })
    return rows


def compute_distance_matrix(msa: MSA, model: str = "k2p", gap_mode: str = "complete") -> DistanceMatrix:
    """Tinh ma tran khoang cach doi xung n x n (duong cheo = 0)."""
    model = _check_model(model)
    gap_mode = _check_gap_mode(gap_mode)
    n = msa.n_taxa
    if n < 2:
        raise ValueError("Can it nhat 2 loai de tinh ma tran khoang cach.")

    matrix = [[0.0] * n for _ in range(n)]
    for row in pairwise_stats(msa, gap_mode):
        i = msa.labels.index(row["taxon_i"])
        j = msa.labels.index(row["taxon_j"])
        try:
            d = distance_from_counts(row, model)
        except ValueError as exc:
            raise ValueError(
                f"[{msa.gene} | {model} | {gap_mode}] cap ({row['taxon_i']}, {row['taxon_j']}): {exc}"
            ) from exc
        matrix[i][j] = matrix[j][i] = d

    return DistanceMatrix(labels=list(msa.labels), matrix=matrix, model=model,
                          gap_mode=gap_mode, gene=msa.gene)


def distance_matrix_from_file(path: str | Path, model: str = "k2p", gap_mode: str = "complete",
                              gene: str | None = None) -> DistanceMatrix:
    """Doc file MSA (FASTA da giong hang) roi tinh ma tran khoang cach."""
    return compute_distance_matrix(read_msa(path, gene=gene), model=model, gap_mode=gap_mode)

# 4. output
def format_matrix(dm: DistanceMatrix, digits: int = 4) -> str:
    """Chuoi bang n x n de in ra man hinh."""
    w = max(9, digits + 4)
    lines = [f"{dm.gene} | model={dm.model} | gap={dm.gap_mode}",
             " " * 9 + "".join(f"{lb:>{w}}" for lb in dm.labels)]
    for lb, row in zip(dm.labels, dm.matrix):
        lines.append(f"{lb:<9}" + "".join(f"{v:>{w}.{digits}f}" for v in row))
    return "\n".join(lines)


def to_phylip(dm: DistanceMatrix, digits: int = 6) -> str:
    """Dinh dang ma tran vuong PHYLIP (ten loai can trai 10 ky tu) - dung cho M9 (neighbor, fitch)."""
    for lb in dm.labels:
        if len(lb) > 10:
            raise ValueError(f"Ten '{lb}' dai hon 10 ky tu, PHYLIP se cat mat.")
    out = [f"{dm.n_taxa:>5}"]
    for lb, row in zip(dm.labels, dm.matrix):
        out.append(f"{lb:<10}" + " ".join(f"{v:.{digits}f}" for v in row))
    return "\n".join(out) + "\n"


def write_matrix_tsv(dm: DistanceMatrix, path: str | Path, digits: int = 6) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["taxon", *dm.labels])
        for lb, row in zip(dm.labels, dm.matrix):
            w.writerow([lb, *(f"{v:.{digits}f}" for v in row)])
    return p


def check_matrix(dm: DistanceMatrix, tol: float = 1e-12) -> None:
    """Kiem tra tinh chat co ban: vuong, doi xung, duong cheo 0, khong am."""
    n = dm.n_taxa
    if len(dm.matrix) != n or any(len(r) != n for r in dm.matrix):
        raise AssertionError("Ma tran khong vuong n x n.")
    for i in range(n):
        if abs(dm.matrix[i][i]) > tol:
            raise AssertionError(f"Duong cheo tai {dm.labels[i]} khac 0.")
        for j in range(n):
            if abs(dm.matrix[i][j] - dm.matrix[j][i]) > tol:
                raise AssertionError(f"Khong doi xung tai ({dm.labels[i]}, {dm.labels[j]}).")
            if dm.matrix[i][j] < 0:
                raise AssertionError(f"Khoang cach am tai ({dm.labels[i]}, {dm.labels[j]}).")



# 5. Chay toan bo M3
def run_m3(msa_dir: Path, out_dir: Path | None = None, *,
           genes: tuple[str, ...] = DEFAULT_GENES, models: tuple[str, ...] = MODELS,
           gap_modes: tuple[str, ...] = GAP_MODES, verbose: bool = True) -> dict[tuple[str, str, str], DistanceMatrix]:
    """Tinh moi to hop gen x mo hinh x che do gap. Tra ve dict {(gene, model, gap_mode): DistanceMatrix}.

    Neu out_dir khac None: luu <gene>_<model>_<gap>.tsv / .phy va m3_summary.tsv.
    To hop nao bi bao hoa se duoc ghi lai trong summary (status = ERROR) thay vi dung ca chuong trinh.
    """
    results: dict[tuple[str, str, str], DistanceMatrix] = {}
    summary: list[dict[str, Any]] = []
    for gene in genes:
        msa = read_msa(Path(msa_dir) / f"{gene}.fasta", gene=gene)
        for gap_mode in gap_modes:
            for model in models:
                key = (gene, model, gap_mode)
                try:
                    dm = compute_distance_matrix(msa, model=model, gap_mode=gap_mode)
                    check_matrix(dm)
                except ValueError as exc:
                    summary.append({"gene": gene, "model": model, "gap_mode": gap_mode,
                                    "status": "ERROR", "message": str(exc)})
                    if verbose:
                        print(f"[M3] LOI {gene}/{model}/{gap_mode}: {exc}")
                    continue
                results[key] = dm
                pairs = [(dm.matrix[i][j], dm.labels[i], dm.labels[j])
                         for i in range(dm.n_taxa) for j in range(i + 1, dm.n_taxa)]
                dmin, dmax = min(pairs), max(pairs)
                summary.append({
                    "gene": gene, "model": model, "gap_mode": gap_mode, "status": "OK",
                    "min_d": round(dmin[0], 6), "closest_pair": f"{dmin[1]}-{dmin[2]}",
                    "max_d": round(dmax[0], 6), "farthest_pair": f"{dmax[1]}-{dmax[2]}",
                    "message": "",
                })
                if out_dir is not None:
                    stem = Path(out_dir) / f"{gene}_{model}_{gap_mode}"
                    write_matrix_tsv(dm, stem.with_suffix(".tsv"))
                    stem.with_suffix(".phy").write_text(to_phylip(dm), encoding="utf-8")
                if verbose:
                    print(format_matrix(dm) + "\n")

    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fields = ["gene", "model", "gap_mode", "status", "min_d", "closest_pair",
                  "max_d", "farthest_pair", "message"]
        with (Path(out_dir) / "m3_summary.tsv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(summary)
        if verbose:
            n_ok = sum(1 for r in summary if r["status"] == "OK")
            print(f"[M3] Hoan tat {n_ok}/{len(summary)} to hop. Ket qua luu tai {out_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Module M3: Ma tran khoang cach p / JC69 / K2P.")
    parser.add_argument("--msa-dir", type=Path, default=Path("data_M1_tinsinh/data/msa"),
                        help="Thu muc chua 4 file MSA tu M2.")
    parser.add_argument("--out-dir", type=Path, default=Path("data_M1_tinsinh/data/distances"),
                        help="Thu muc luu ma tran (.tsv, .phy) va m3_summary.tsv.")
    parser.add_argument("--genes", nargs="+", default=list(DEFAULT_GENES))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--gap-modes", nargs="+", default=list(GAP_MODES), choices=GAP_MODES)
    args = parser.parse_args()
    run_m3(args.msa_dir, args.out_dir, genes=tuple(args.genes),
           models=tuple(args.models), gap_modes=tuple(args.gap_modes))


if __name__ == "__main__":
    main()
