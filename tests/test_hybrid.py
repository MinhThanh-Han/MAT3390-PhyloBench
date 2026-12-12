"""Unit tests cho module M6 (`src/hybrid.py`)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest

from src.distances import distance_matrix_from_file
from src.hybrid import compare_nj_hybrid_fm, run_hybrid
from src.interfaces import DistanceMatrix
from src.metrics import REF_TREE_6, robinson_foulds
from src.newick import TreeNode, pairwise_distances
from src.nj import run_nj

MSA_DIR = ROOT_DIR / "data_M1_tinsinh" / "data" / "msa"

DM_SECTION4 = DistanceMatrix(
    labels=["A", "B", "C", "D"],
    matrix=[
        [0.0, 6.0, 4.0, 9.0],
        [6.0, 0.0, 8.0, 15.0],
        [4.0, 8.0, 0.0, 7.0],
        [9.0, 15.0, 7.0, 0.0],
    ],
    model="p",
    gap_mode="complete",
    gene="section4",
)

DM_NEGATIVE_NJ = DistanceMatrix(
    labels=["A", "B", "C", "D"],
    matrix=[
        [0.0, 7.0, 7.0, 1.0],
        [7.0, 0.0, 2.0, 12.0],
        [7.0, 2.0, 0.0, 11.0],
        [1.0, 12.0, 11.0, 0.0],
    ],
    model="p",
    gap_mode="complete",
    gene="negative_nj_case",
)


def _make_additive_dm(n: int, seed: int = 42) -> DistanceMatrix:
    """Tao ma tran cong tinh chinh xac tu mot cay ngau nhien n loai."""
    rng = random.Random(seed)
    labels = [f"T{k}" for k in range(n)]
    pool = [TreeNode(name=lb, branch_length=rng.uniform(0.05, 0.5)) for lb in labels]
    while len(pool) > 2:
        a = pool.pop(rng.randrange(len(pool)))
        b = pool.pop(rng.randrange(len(pool)))
        pool.append(TreeNode(children=[a, b], branch_length=rng.uniform(0.05, 0.5)))
    tree = TreeNode(children=pool)
    dists = pairwise_distances(tree)
    mat = [
        [
            0.0 if i == j else dists.get((labels[i], labels[j]), dists.get((labels[j], labels[i]), 0.0))
            for j in range(n)
        ]
        for i in range(n)
    ]
    return DistanceMatrix(labels=labels, matrix=mat, model="p", gap_mode="complete", gene=f"add_{n}")


def test_run_hybrid_section4_matches_fm_and_reduces_efm() -> None:
    nj_res = run_nj(DM_SECTION4)
    hyb_wls = run_hybrid(DM_SECTION4, non_negative=False)
    hyb_nnls = run_hybrid(DM_SECTION4, non_negative=True)

    assert hyb_wls.method == "hybrid"
    assert hyb_nnls.method == "hybrid_nnls"

    # Khop dung gia tri ly thuyet Muc 4 PIPELINE.md
    assert nj_res.e_fm == pytest.approx(0.023729, abs=1e-5)
    assert hyb_wls.e_fm == pytest.approx(0.010363, abs=1e-5)
    assert hyb_nnls.e_fm == pytest.approx(0.010363, abs=1e-5)
    assert hyb_wls.e_fm is not None and nj_res.e_fm is not None
    assert hyb_wls.e_fm < nj_res.e_fm

    # Hybrid giu nguyen topology cua NJ
    assert robinson_foulds(hyb_wls, nj_res)["rf"] == 0
    assert hyb_wls.logs and hyb_wls.logs[0]["e_fm_reduction_pct"] == pytest.approx(56.33, abs=0.1)


def test_run_hybrid_additive_matrix_zero_error() -> None:
    dm_add = _make_additive_dm(6, seed=7)
    hyb = run_hybrid(dm_add, non_negative=False)
    hyb_nnls = run_hybrid(dm_add, non_negative=True)

    assert hyb.e_fm == pytest.approx(0.0, abs=1e-10)
    assert hyb_nnls.e_fm == pytest.approx(0.0, abs=1e-10)
    assert hyb.n_negative_branches == 0
    assert hyb_nnls.n_negative_branches == 0


def test_run_hybrid_nnls_eliminates_negative_branches() -> None:
    nj_res = run_nj(DM_NEGATIVE_NJ)
    hyb_wls = run_hybrid(DM_NEGATIVE_NJ, non_negative=False)
    hyb_nnls = run_hybrid(DM_NEGATIVE_NJ, non_negative=True)

    assert nj_res.n_negative_branches >= 1
    assert hyb_nnls.n_negative_branches == 0
    assert all(length >= -1e-12 for _, _, length in hyb_nnls.edges)
    # Hybrid-WLS khong rang buoc luon co E_FM <= NJ
    assert hyb_wls.e_fm is not None and nj_res.e_fm is not None
    assert hyb_wls.e_fm <= nj_res.e_fm + 1e-12


def test_run_hybrid_hbb_zero_distance_safe() -> None:
    dm_hbb = distance_matrix_from_file(MSA_DIR / "HBB.fasta", model="k2p", gap_mode="complete", gene="HBB")
    hyb_wls = run_hybrid(dm_hbb, non_negative=False, eps=1e-6)
    hyb_nnls = run_hybrid(dm_hbb, non_negative=True, eps=1e-6)

    assert hyb_wls.e_fm is not None and math.isfinite(hyb_wls.e_fm)
    assert hyb_nnls.e_fm is not None and math.isfinite(hyb_nnls.e_fm)
    assert hyb_nnls.n_negative_branches == 0
    assert robinson_foulds(hyb_wls, REF_TREE_6)["rf"] == 0


def test_compare_nj_hybrid_fm_section4_and_large_n_skips_fm() -> None:
    cmp4 = compare_nj_hybrid_fm(DM_SECTION4, non_negative=False)
    assert cmp4["fm"] is not None
    assert cmp4["same_topology_as_fm"] is True
    assert cmp4["rf_hybrid_vs_fm"] == 0
    assert cmp4["hybrid"].e_fm == pytest.approx(cmp4["fm"].e_fm, abs=1e-10)
    assert cmp4["efm_reduction_pct"] == pytest.approx(56.33, abs=0.1)

    # Voi n = 8 (> max_fm_taxa=7), bo qua FM vet can nhung Hybrid van chay nhanh
    dm8 = _make_additive_dm(8, seed=11)
    cmp8 = compare_nj_hybrid_fm(dm8, non_negative=True, max_fm_taxa=7)
    assert cmp8["fm"] is None
    assert cmp8["fm_top"] == []
    assert cmp8["same_topology_as_fm"] is None
    assert cmp8["hybrid"].e_fm == pytest.approx(0.0, abs=1e-10)
    assert cmp8["hybrid"].n_negative_branches == 0


@pytest.mark.parametrize("gene", ["MT-CYB", "COI", "16S", "HBB"])
def test_compare_nj_hybrid_fm_real_4_genes(gene: str) -> None:
    dm = distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", model="k2p", gap_mode="pairwise", gene=gene)
    cmp_wls = compare_nj_hybrid_fm(dm, non_negative=False)
    cmp_nnls = compare_nj_hybrid_fm(dm, non_negative=True)

    nj = cmp_wls["nj"]
    hyb_wls = cmp_wls["hybrid"]
    hyb_nnls = cmp_nnls["hybrid"]
    fm_wls = cmp_wls["fm"]

    assert fm_wls is not None
    # Topology Hybrid luon trung khop 100% NJ
    assert robinson_foulds(hyb_wls, nj)["rf"] == 0
    assert robinson_foulds(hyb_nnls, nj)["rf"] == 0
    # Bat dang thuc co ban: FM <= Hybrid-WLS <= NJ
    assert fm_wls.e_fm <= hyb_wls.e_fm + 1e-12
    assert hyb_wls.e_fm <= nj.e_fm + 1e-12
    # Neu Hybrid cung topology FM thi E_FM phai bang nhau
    if cmp_wls["same_topology_as_fm"]:
        assert hyb_wls.e_fm == pytest.approx(fm_wls.e_fm, abs=1e-10)
    # Hybrid-NNLS khong bao gio co nhanh am
    assert hyb_nnls.n_negative_branches == 0
    assert cmp_wls["rf_nj_vs_ref"] is not None
    assert cmp_wls["rf_hybrid_vs_ref"] == cmp_wls["rf_nj_vs_ref"]
