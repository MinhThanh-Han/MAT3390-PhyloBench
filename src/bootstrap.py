from __future__ import annotations

import random
from collections import Counter
from typing import Any, Callable

from .distances import compute_distance_matrix
from .interfaces import MSA, DistanceMatrix, TreeResult
from .metrics import _as_tree
from .newick import Bipartition, TreeNode, extract_bipartitions

TreeBuilder = Callable[[DistanceMatrix], TreeResult | TreeNode | str]

CLADE_HOMO_PAN = frozenset({"Homo_sap", "Pan_tro"})
CLADE_HOMO_PAN_GOR = frozenset({"Homo_sap", "Pan_tro", "Gor_gor"})


def make_bipartition(clade: set[str] | frozenset[str], all_labels: list[str]) -> Bipartition:
    """Chuyen tap loai (vd {'Homo_sap', 'Pan_tro'}) thanh Bipartition khop voi M7."""
    side_a = frozenset(clade)
    side_b = frozenset(all_labels) - side_a
    if not side_a or not side_b:
        raise ValueError("Clade khong hop le (rong hoac chua toan bo loai).")
    return frozenset({side_a, side_b})

# Hàm 1 – resample_msa(msa, rng) (Bốc ngẫu nhiên có hoàn lại 𝐿 cột)

def resample_msa(msa: MSA, rng: random.Random) -> MSA:
    """Tao 1 MSA gia lap moi bang cach boc ngau nhien CO HOAN LAI L cot tu MSA goc."""
    L = msa.length
    if L == 0:
        raise ValueError("MSA rong, khong the bootstrap.")

    cols = [rng.randrange(L) for _ in range(L)]
    boot_seqs = ["".join(seq[c] for c in cols) for seq in msa.sequences]
    return MSA(gene=msa.gene, labels=list(msa.labels), sequences=boot_seqs)

# Hàm 2 – run_bootstrap(...) (Vòng lặp chạy Bootstrap B lần)

def run_bootstrap(
    msa: MSA,
    tree_builder: TreeBuilder,
    *,
    model: str = "k2p",
    gap_mode: str = "complete",
    n_replicates: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Chay Bootstrap n_replicates lan va tinh ty le % ho tro cho tung phan hoach."""
    if n_replicates <= 0:
        raise ValueError("n_replicates phai lon hon 0.")

    rng = random.Random(seed)
    counts: Counter[Bipartition] = Counter()
    n_success = 0
    n_failed = 0

    for _ in range(n_replicates):
        boot_msa = resample_msa(msa, rng)
        try:
            dm = compute_distance_matrix(boot_msa, model=model, gap_mode=gap_mode)
            tree = _as_tree(tree_builder(dm))
        except ValueError:
            # Bo qua mau bootstrap bi bao hoa dot bien hoac L = 0
            n_failed += 1
            continue

        n_success += 1
        for bp in extract_bipartitions(tree, include_trivial=False):
            counts[bp] += 1

    if n_success == 0:
        raise RuntimeError("Toan bo mau bootstrap deu that bai (kiem tra bao hoa / du lieu).")

    support_pct: dict[Bipartition, float] = {
        bp: round(100.0 * cnt / n_success, 2)
        for bp, cnt in counts.most_common()
    }

    # Tra san ty le ho tro cho 2 nhanh chinh trong bao cao (neu du 6 loai linh truong)
    target_support: dict[str, float] = {}
    label_set = set(msa.labels)
    if CLADE_HOMO_PAN.issubset(label_set) and len(label_set) > len(CLADE_HOMO_PAN):
        bp_hp = make_bipartition(CLADE_HOMO_PAN, msa.labels)
        target_support["Homo_Pan"] = support_pct.get(bp_hp, 0.0)
    if CLADE_HOMO_PAN_GOR.issubset(label_set) and len(label_set) > len(CLADE_HOMO_PAN_GOR):
        bp_hpg = make_bipartition(CLADE_HOMO_PAN_GOR, msa.labels)
        target_support["Homo_Pan_Gorilla"] = support_pct.get(bp_hpg, 0.0)

    return {
        "gene": msa.gene,
        "model": model,
        "gap_mode": gap_mode,
        "n_replicates": n_replicates,
        "n_success": n_success,
        "n_failed": n_failed,
        "seed": seed,
        "support_pct": support_pct,
        "target_support": target_support,
    }

def format_bipartition(bp: Bipartition) -> str:
    """In phan hoach dang '{Homo_sap, Pan_tro} | {Bos_tau, Gor_gor, Mac_mul, Pon_abe}'."""
    sides = sorted((sorted(s) for s in bp), key=lambda x: (len(x), x))
    return f"{{{', '.join(sides[0])}}} | {{{', '.join(sides[1])}}}"