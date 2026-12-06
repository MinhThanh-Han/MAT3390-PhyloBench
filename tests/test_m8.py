"""Kiem thu Module M8 (src/metrics.py va src/bootstrap.py)."""

from __future__ import annotations

import io
import random
from pathlib import Path

import pytest
from Bio import Phylo
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor, _DistanceMatrix

from src.bootstrap import format_bipartition, resample_msa, run_bootstrap
from src.interfaces import DistanceMatrix
from src.metrics import (
    REF_TREE_6,
    compare_trees,
    count_negative_branches,
    evaluate_wls_fit,
    robinson_foulds,
)
from src.msa_io import read_msa

ROOT = Path(__file__).resolve().parents[1]
MSA_DIR = ROOT / "data_M1_tinsinh" / "data" / "msa"

DM_4 = DistanceMatrix(
    labels=["A", "B", "C", "D"],
    matrix=[
        [0.0, 6.0, 4.0, 9.0],
        [6.0, 0.0, 8.0, 15.0],
        [4.0, 8.0, 0.0, 7.0],
        [9.0, 15.0, 7.0, 0.0],
    ],
    model="p",
    gap_mode="complete",
    gene="example4",
)
NWK_4_NJ = "((A:0.5,B:5.5):2.5,(C:0.5,D:6.5):0.0);"
NWK_4_FM = "((A:0.7927,B:5.2073):2.3756,(C:0.7487,D:6.2513):0.0);"


def test_rf_identical_trees_is_zero():
    unrooted_6 = "(((Homo_sap:1,Pan_tro:1):1,Gor_gor:1):1,Pon_abe:1,(Mac_mul:1,Bos_tau:1):1);"
    res = robinson_foulds(unrooted_6, REF_TREE_6)
    assert res["rf"] == 0
    assert res["max_rf"] == 6
    assert res["rf_norm"] == 0.0
    assert res["same_topology"] is True


def test_rf_swapped_branch_is_two():
    swapped = "(((((Gor_gor,Pan_tro),Homo_sap),Pon_abe),Mac_mul),Bos_tau);"
    res = robinson_foulds(swapped, REF_TREE_6)
    assert res["rf"] == 2
    assert res["rf_norm"] == pytest.approx(2 / 6)
    assert res["same_topology"] is False


def test_rf_4_taxa_different_topology():
    res = robinson_foulds("((A:1,B:1):1,(C:1,D:1):1);", "((A:1,C:1):1,(B:1,D:1):1);")
    assert res["rf"] == 2 and res["max_rf"] == 2 and res["rf_norm"] == 1.0


def test_rf_mismatched_leaves_raises():
    with pytest.raises(ValueError, match="tap la"):
        robinson_foulds("((A,B),(C,D));", "((A,B),(C,E));")


def test_compare_trees_reports_rf_and_max_dist_diff():
    res = compare_trees(NWK_4_NJ, NWK_4_FM)
    assert res["same_topology"] is True
    assert res["max_pairwise_dist_diff"] > 0.0


def test_wls_fit_matches_section_4_hand_calculation():
    fit_nj = evaluate_wls_fit(NWK_4_NJ, DM_4)
    fit_fm = evaluate_wls_fit(NWK_4_FM, DM_4)

    assert fit_nj["e_fm"] == pytest.approx(0.023729, abs=1e-5)
    assert fit_fm["e_fm"] == pytest.approx(0.010363, abs=1e-4)
    assert fit_fm["e_fm"] < fit_nj["e_fm"]
    assert fit_fm["percent_sd"] is not None
    assert fit_fm["percent_sd_phylip"] is not None


def test_wls_fit_handles_zero_distance_without_div_zero():
    dm_zero = DistanceMatrix(
        labels=["A", "B", "C", "D"],
        matrix=[
            [0.0, 0.0, 0.2, 0.2],
            [0.0, 0.0, 0.2, 0.2],
            [0.2, 0.2, 0.0, 0.1],
            [0.2, 0.2, 0.1, 0.0],
        ],
        model="p",
        gap_mode="complete",
        gene="zero_edge",
    )
    fit = evaluate_wls_fit("((A:0.0,B:0.0):0.15,(C:0.05,D:0.05):0.0);", dm_zero)
    assert fit["e_fm"] == pytest.approx(0.0, abs=1e-9)


def test_count_negative_branches():
    assert count_negative_branches("((A:-0.05,B:0.2):0.1,(C:-0.01,D:0.3):0.0);") == 2
    assert count_negative_branches("((A:-1e-16,B:0.2):0.1,(C:0.0,D:0.3):0.0);") == 0


def _biopython_nj(dm: DistanceMatrix) -> str:
    lower = [[dm.matrix[i][j] for j in range(i + 1)] for i in range(dm.n_taxa)]
    bio_dm = _DistanceMatrix(names=list(dm.labels), matrix=lower)
    tree = DistanceTreeConstructor().nj(bio_dm)
    buf = io.StringIO()
    Phylo.write(tree, buf, "newick")
    return buf.getvalue().strip()


@pytest.mark.skipif(not (MSA_DIR / "16S.fasta").exists(), reason="Chua co MSA M2")
def test_bootstrap_reproducible_and_high_support_on_16s():
    msa = read_msa(MSA_DIR / "16S.fasta", gene="16S")

    boot_msa = resample_msa(msa, random.Random(42))
    assert boot_msa.length == msa.length

    r1 = run_bootstrap(msa, _biopython_nj, model="k2p", gap_mode="complete", n_replicates=30, seed=42)
    r2 = run_bootstrap(msa, _biopython_nj, model="k2p", gap_mode="complete", n_replicates=30, seed=42)

    assert r1["support_pct"] == r2["support_pct"]
    assert r1["n_success"] == 30 and r1["n_failed"] == 0
    assert 0.0 <= r1["target_support"]["Homo_Pan"] <= 100.0
    assert r1["target_support"]["Homo_Pan_Gorilla"] >= 90.0
    for bp in r1["support_pct"]:
        assert "|" in format_bipartition(bp)
