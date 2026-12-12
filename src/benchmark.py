"""Module M10: Benchmark thoi gian, RAM dinh va tong hop thuc nghiem toan pipeline."""

from __future__ import annotations

import gc
import math
import random
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

from .distances import distance_matrix_from_file
from .fm import run_fm
from .hybrid import run_hybrid
from .interfaces import DistanceMatrix, TreeResult
from .metrics import REF_TREE_6, robinson_foulds
from .newick import TreeNode, pairwise_distances
from .nj import run_nj

DEFAULT_GENES: tuple[str, ...] = ("MT-CYB", "COI", "16S", "HBB")
DEFAULT_MODELS: tuple[str, ...] = ("p", "jc69", "k2p")
DEFAULT_GAP_MODES: tuple[str, ...] = ("complete", "pairwise")


def count_unrooted_binary_trees(n: int) -> int:
    """Tinh (2n - 5)!! — tong so cay nhi phan khong goc cua n loai (n >= 3)."""
    if n < 3:
        raise ValueError(f"Can it nhat 3 loai, nhan duoc {n}.")
    if n == 3:
        return 1
    return math.prod(range(1, 2 * n - 4, 2))


def make_synthetic_dm(
    n: int,
    *,
    noise: float = 0.03,
    seed: int = 42,
) -> DistanceMatrix:
    """Sinh ma tran khoang cach n x n tu cay ngau nhien (co the cong nhieu ty le)."""
    if n < 3:
        raise ValueError(f"Can it nhat 3 loai, nhan duoc {n}.")
    if noise < 0.0:
        raise ValueError(f"noise phai >= 0, nhan duoc {noise}.")

    rng = random.Random(seed)
    labels = [f"T{k}" for k in range(n)]
    pool = [TreeNode(name=lb, branch_length=rng.uniform(0.05, 0.40)) for lb in labels]
    while len(pool) > 2:
        a = pool.pop(rng.randrange(len(pool)))
        b = pool.pop(rng.randrange(len(pool)))
        pool.append(TreeNode(children=[a, b], branch_length=rng.uniform(0.05, 0.40)))

    tree = TreeNode(children=pool)
    dists = pairwise_distances(tree)

    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            base = dists.get((labels[i], labels[j]), dists.get((labels[j], labels[i]), 0.1))
            factor = 1.0 + rng.uniform(-noise, noise) if noise > 0.0 else 1.0
            val = max(1e-4, base * factor)
            mat[i][j] = val
            mat[j][i] = val

    return DistanceMatrix(
        labels=labels,
        matrix=mat,
        model="p",
        gap_mode="complete",
        gene=f"sim_n{n}",
    )


def measure_method(
    fn: Callable[[DistanceMatrix], Any],
    dm: DistanceMatrix,
    *,
    n_repeats: int = 1,
) -> dict[str, Any]:
    """Do thoi gian chay (ms, trung vi) va RAM dinh (KB) cua mot ham dung cay."""
    if n_repeats < 1:
        raise ValueError(f"n_repeats phai >= 1, nhan duoc {n_repeats}.")

    times_ms: list[float] = []
    peaks_kb: list[float] = []
    last_result: Any = None

    for _ in range(n_repeats):
        gc.collect()
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            last_result = fn(dm)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        times_ms.append(elapsed_ms)
        peaks_kb.append(peak_bytes / 1024.0)

    return {
        "runtime_ms": statistics.median(times_ms),
        "peak_ram_kb": max(peaks_kb),
        "result": last_result,
    }


def benchmark_scaling(
    sizes: tuple[int, ...] = (4, 5, 6, 7, 8, 10),
    *,
    max_fm_taxa: int = 7,
    noise: float = 0.03,
    n_repeats: int = 3,
    seed: int = 42,
    eps: float = 1e-6,
) -> list[dict[str, Any]]:
    """Do thoi gian (ms) va RAM dinh (KB) cua NJ, FM va Hybrid theo so loai n.

    Voi n > max_fm_taxa (mac dinh n >= 8), tu dong bo qua FM vet can va dung Hybrid thay the.
    """
    rows: list[dict[str, Any]] = []

    methods: list[tuple[str, Callable[[DistanceMatrix], Any], bool]] = [
        ("nj", run_nj, False),
        ("hybrid_wls", lambda d: run_hybrid(d, non_negative=False, eps=eps), False),
        ("hybrid_nnls", lambda d: run_hybrid(d, non_negative=True, eps=eps), False),
        ("fm_wls", lambda d: run_fm(d, non_negative=False, top_k=10, eps=eps), True),
        ("fm_nnls", lambda d: run_fm(d, non_negative=True, top_k=10, eps=eps), True),
    ]

    for n in sizes:
        dm = make_synthetic_dm(n, noise=noise, seed=seed + n)
        n_trees = count_unrooted_binary_trees(n)
        for method_name, fn, is_exhaustive in methods:
            if is_exhaustive and n > max_fm_taxa:
                rows.append(
                    {
                        "n_taxa": n,
                        "n_unrooted_trees": n_trees,
                        "method": method_name,
                        "skipped": True,
                        "runtime_ms": None,
                        "peak_ram_kb": None,
                        "e_fm": None,
                        "n_negative_branches": None,
                    }
                )
                continue

            # Voi FM vet can khi n >= 7 (945 cay), do 1 lan de tiet kiem thoi gian
            reps = 1 if (is_exhaustive and n >= 7) else n_repeats
            m = measure_method(fn, dm, n_repeats=reps)
            raw_res = m["result"]
            tree_res: TreeResult = raw_res[0] if isinstance(raw_res, tuple) else raw_res

            rows.append(
                {
                    "n_taxa": n,
                    "n_unrooted_trees": n_trees,
                    "method": method_name,
                    "skipped": False,
                    "runtime_ms": m["runtime_ms"],
                    "peak_ram_kb": m["peak_ram_kb"],
                    "e_fm": tree_res.e_fm,
                    "n_negative_branches": tree_res.n_negative_branches,
                }
            )

    return rows


def run_full_experiment(
    msa_dir: str | Path,
    *,
    genes: tuple[str, ...] = DEFAULT_GENES,
    models: tuple[str, ...] = DEFAULT_MODELS,
    gap_modes: tuple[str, ...] = DEFAULT_GAP_MODES,
    eps: float = 1e-6,
    top_k: int = 10,
) -> dict[str, Any]:
    """Chay tong hop toan bo 24 ma tran that (4 gen x 3 mo hinh x 2 gap) cho NJ, FM va Hybrid."""
    msa_path = Path(msa_dir)
    records: list[dict[str, Any]] = []
    top10_fm: dict[tuple[str, str, str], list[TreeResult]] = {}

    for gene in genes:
        fasta_file = msa_path / f"{gene}.fasta"
        for model in models:
            for gap in gap_modes:
                dm = distance_matrix_from_file(fasta_file, model=model, gap_mode=gap, gene=gene)

                nj_res = run_nj(dm)
                hyb_wls = run_hybrid(dm, non_negative=False, eps=eps)
                hyb_nnls = run_hybrid(dm, non_negative=True, eps=eps)
                fm_wls, fm_top = run_fm(dm, non_negative=False, top_k=top_k, eps=eps)
                fm_nnls, _ = run_fm(dm, non_negative=True, top_k=top_k, eps=eps)

                top10_fm[(gene, model, gap)] = fm_top

                efm_red_pct = (
                    100.0 * (nj_res.e_fm - hyb_wls.e_fm) / nj_res.e_fm
                    if (nj_res.e_fm is not None and hyb_wls.e_fm is not None and nj_res.e_fm > 1e-15)
                    else 0.0
                )

                rf_nj_ref = robinson_foulds(nj_res, REF_TREE_6)["rf"]
                rf_hyb_ref = robinson_foulds(hyb_wls, REF_TREE_6)["rf"]
                rf_fm_ref = robinson_foulds(fm_wls, REF_TREE_6)["rf"]
                rf_fm_nnls_ref = robinson_foulds(fm_nnls, REF_TREE_6)["rf"]
                rf_hyb_fm = robinson_foulds(hyb_wls, fm_wls)["rf"]

                records.append(
                    {
                        "gene": gene,
                        "model": model,
                        "gap_mode": gap,
                        "nj": nj_res,
                        "hybrid_wls": hyb_wls,
                        "hybrid_nnls": hyb_nnls,
                        "fm_wls": fm_wls,
                        "fm_nnls": fm_nnls,
                        "efm_reduction_pct": efm_red_pct,
                        "rf_nj_ref": rf_nj_ref,
                        "rf_hybrid_ref": rf_hyb_ref,
                        "rf_fm_wls_ref": rf_fm_ref,
                        "rf_fm_nnls_ref": rf_fm_nnls_ref,
                        "rf_hybrid_fm": rf_hyb_fm,
                        "same_topology_hyb_fm": rf_hyb_fm == 0,
                    }
                )

    return {
        "records": records,
        "top10_fm": top10_fm,
    }
