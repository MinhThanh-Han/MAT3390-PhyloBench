"""Kiem thu Module M9 (src/compare_tools.py): doi chieu Bio.Phylo va PHYLIP."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.compare_tools import (
    compare_against_external,
    find_phylip_tool,
    run_biopython_nj,
)
from src.distances import distance_matrix_from_file
from src.interfaces import DistanceMatrix, TreeResult
from src.metrics import compare_trees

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


def test_find_phylip_tool_rejects_unknown_program():
    with pytest.raises(ValueError, match="neighbor"):
        find_phylip_tool("muscle")


def test_run_biopython_nj_matches_section_4_hand_calculation():
    res = run_biopython_nj(DM_4)
    assert isinstance(res, TreeResult)
    assert res.method == "biopython_nj"
    assert res.n_negative_branches == 0
    assert res.e_fm == pytest.approx(0.023729, abs=1e-5)

    cmp = compare_trees(NWK_4_NJ, res)
    assert cmp["rf"] == 0
    assert cmp["same_topology"] is True
    assert cmp["max_pairwise_dist_diff"] < 1e-6


def test_compare_against_external_nj_on_section_4():
    rows = compare_against_external(DM_4, NWK_4_NJ, method_type="nj", include_phylip=True)
    by_tool = {r["reference_tool"]: r for r in rows}

    assert "biopython_nj" in by_tool
    bio = by_tool["biopython_nj"]
    assert bio["status"] == "OK"
    assert bio["rf"] == 0
    assert bio["same_topology"] is True
    assert bio["max_pairwise_dist_diff"] < 1e-6

    assert "phylip_neighbor" in by_tool
    assert by_tool["phylip_neighbor"]["status"].startswith(("OK", "SKIPPED"))


def test_compare_against_external_fm_handles_optional_phylip():
    rows = compare_against_external(DM_4, NWK_4_FM, method_type="fm", include_phylip=True)
    assert len(rows) == 1
    assert rows[0]["reference_tool"] == "phylip_fitch"
    assert rows[0]["status"].startswith(("OK", "SKIPPED"))


def test_compare_against_external_invalid_method_raises():
    with pytest.raises(ValueError, match="method_type"):
        compare_against_external(DM_4, NWK_4_NJ, method_type="upgma")


@pytest.mark.skipif(not MSA_DIR.exists(), reason="Chua co du lieu MSA M2")
@pytest.mark.parametrize("gene", ("MT-CYB", "COI", "16S", "HBB"))
def test_run_biopython_nj_on_real_4_genes(gene):
    dm = distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", model="k2p", gap_mode="pairwise", gene=gene)
    res = run_biopython_nj(dm)
    assert res.method == "biopython_nj"
    assert res.e_fm is not None and res.e_fm >= 0.0
    assert res.percent_sd_phylip is not None
    assert res.runtime_ms >= 0.0
