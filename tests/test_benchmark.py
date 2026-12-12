"""Unit tests & End-to-End tests cho Module M10 (`src/benchmark.py` va 4 nhom PIPELINE.md)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest

from src.benchmark import (
    benchmark_scaling,
    count_unrooted_binary_trees,
    make_synthetic_dm,
    measure_method,
    run_full_experiment,
)
from src.distances import compute_distance_matrix, distance_matrix_from_file
from src.fm import run_fm
from src.hybrid import run_hybrid
from src.interfaces import MSA, DistanceMatrix
from src.metrics import REF_TREE_6, robinson_foulds
from src.msa_io import validate_msa
from src.newick import pairwise_distances, parse_newick
from src.nj import run_nj

MSA_DIR = ROOT_DIR / "data_M1_tinsinh" / "data" / "msa"


# ---------------------------------------------------------------------------
# 1. Unit tests cho cac ham trong src/benchmark.py
# ---------------------------------------------------------------------------


def test_count_unrooted_binary_trees_known_values() -> None:
    assert count_unrooted_binary_trees(3) == 1
    assert count_unrooted_binary_trees(4) == 3
    assert count_unrooted_binary_trees(5) == 15
    assert count_unrooted_binary_trees(6) == 105
    assert count_unrooted_binary_trees(7) == 945
    assert count_unrooted_binary_trees(8) == 10_395
    assert count_unrooted_binary_trees(10) == 2_027_025
    with pytest.raises(ValueError):
        count_unrooted_binary_trees(2)


def test_make_synthetic_dm_properties() -> None:
    dm = make_synthetic_dm(6, noise=0.0, seed=123)
    assert dm.n_taxa == 6
    assert len(dm.matrix) == 6
    for i in range(6):
        assert dm.matrix[i][i] == 0.0
        for j in range(i + 1, 6):
            assert dm.matrix[i][j] == pytest.approx(dm.matrix[j][i])
            assert dm.matrix[i][j] > 0.0
    with pytest.raises(ValueError):
        make_synthetic_dm(2)


def test_measure_method_returns_positive_time_and_ram() -> None:
    dm = make_synthetic_dm(6, noise=0.02, seed=5)
    m = measure_method(run_nj, dm, n_repeats=2)
    assert m["runtime_ms"] > 0.0
    assert m["peak_ram_kb"] > 0.0
    assert m["result"].method == "nj"


def test_benchmark_scaling_runs_fm_up_to_max_and_skips_above() -> None:
    rows = benchmark_scaling(sizes=(4, 5, 8), max_fm_taxa=5, n_repeats=1, seed=10)
    assert len(rows) == 3 * 5  # 3 sizes x 5 methods

    # n = 8: NJ va Hybrid chay binh thuong, FM vet can duoc bo qua an toan
    rows_n8 = {r["method"]: r for r in rows if r["n_taxa"] == 8}
    assert rows_n8["nj"]["skipped"] is False
    assert rows_n8["hybrid_wls"]["skipped"] is False
    assert rows_n8["hybrid_nnls"]["skipped"] is False
    assert rows_n8["fm_wls"]["skipped"] is True
    assert rows_n8["fm_nnls"]["skipped"] is True
    assert rows_n8["hybrid_nnls"]["n_negative_branches"] == 0


def test_run_full_experiment_subset_and_invariants() -> None:
    exp = run_full_experiment(
        MSA_DIR,
        genes=("16S", "HBB"),
        models=("p", "k2p"),
        gap_modes=("pairwise",),
        top_k=5,
    )
    records = exp["records"]
    assert len(records) == 4
    for rec in records:
        assert rec["fm_wls"].e_fm <= rec["hybrid_wls"].e_fm + 1e-12
        assert rec["hybrid_wls"].e_fm <= rec["nj"].e_fm + 1e-12
        assert rec["hybrid_nnls"].n_negative_branches == 0
        assert rec["fm_nnls"].n_negative_branches == 0
        assert rec["rf_nj_ref"] == 0
        assert len(exp["top10_fm"][(rec["gene"], rec["model"], rec["gap_mode"])]) == 5


# ---------------------------------------------------------------------------
# 2. Kiem thu tich hop M10 - Du 4 nhom bat buoc trong PIPELINE.md
# ---------------------------------------------------------------------------


def test_m10_group1_perfect_additive_matrix_all_methods() -> None:
    """Nhom 1: Ma tran cong tinh hoan hao -> NJ, FM, Hybrid khoi phuc dung 100%, E_FM = 0."""
    dm = make_synthetic_dm(5, noise=0.0, seed=99)
    nj = run_nj(dm)
    fm, _ = run_fm(dm, non_negative=False)
    hyb = run_hybrid(dm, non_negative=False)

    assert robinson_foulds(nj, fm)["rf"] == 0
    assert robinson_foulds(hyb, fm)["rf"] == 0
    assert nj.e_fm == pytest.approx(0.0, abs=1e-10)
    assert fm.e_fm == pytest.approx(0.0, abs=1e-10)
    assert hyb.e_fm == pytest.approx(0.0, abs=1e-10)

    d_nj = pairwise_distances(parse_newick(nj.newick))
    d_fm = pairwise_distances(parse_newick(fm.newick))
    for pair, val in d_nj.items():
        assert d_fm[pair] == pytest.approx(val, abs=1e-7)


def test_m10_group2_non_clock_noisy_long_branch() -> None:
    """Nhom 2: Vi pham dong ho phan tu co nhieu o nhanh dai (Muc 4 PIPELINE.md)."""
    dm4 = DistanceMatrix(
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
    nj = run_nj(dm4)
    fm, _ = run_fm(dm4, non_negative=False)
    hyb = run_hybrid(dm4, non_negative=False)

    ref4 = "((A,B),(C,D));"
    assert robinson_foulds(nj, ref4)["rf"] == 0
    assert robinson_foulds(fm, ref4)["rf"] == 0
    assert robinson_foulds(hyb, ref4)["rf"] == 0
    assert nj.e_fm == pytest.approx(0.023729, abs=1e-5)
    assert fm.e_fm == pytest.approx(0.010363, abs=1e-5)
    assert hyb.e_fm == pytest.approx(fm.e_fm, abs=1e-10)


def test_m10_group3_edge_cases_negative_branches_and_zero_distance() -> None:
    """Nhom 3: Ca bien nhanh am o NJ, nghiem d >= 0 o NNLS, va D_ij = 0 o HBB."""
    dm_neg = DistanceMatrix(
        labels=["A", "B", "C", "D"],
        matrix=[
            [0.0, 7.0, 7.0, 1.0],
            [7.0, 0.0, 2.0, 12.0],
            [7.0, 2.0, 0.0, 11.0],
            [1.0, 12.0, 11.0, 0.0],
        ],
        model="p",
        gap_mode="complete",
        gene="neg",
    )
    nj = run_nj(dm_neg)
    fm_nnls, _ = run_fm(dm_neg, non_negative=True)
    hyb_nnls = run_hybrid(dm_neg, non_negative=True)

    assert nj.n_negative_branches >= 1
    assert fm_nnls.n_negative_branches == 0
    assert hyb_nnls.n_negative_branches == 0

    # HBB complete deletion co D(Homo_sap, Pan_tro) = 0 -> khong loi chia 0
    dm_hbb = distance_matrix_from_file(MSA_DIR / "HBB.fasta", model="k2p", gap_mode="complete", gene="HBB")
    fm_hbb, _ = run_fm(dm_hbb, non_negative=True, eps=1e-6)
    hyb_hbb = run_hybrid(dm_hbb, non_negative=True, eps=1e-6)
    assert fm_hbb.e_fm is not None and math.isfinite(fm_hbb.e_fm)
    assert hyb_hbb.e_fm is not None and math.isfinite(hyb_hbb.e_fm)
    assert robinson_foulds(fm_hbb, REF_TREE_6)["rf"] == 0


def test_m10_group4_invalid_inputs_and_saturation() -> None:
    """Nhom 4: Dau vao loi (MSA lech do dai, ky tu phi sinh hoc X/Z/so, bao hoa JC69/K2P)."""
    # MSA lech do dai
    with pytest.raises(ValueError):
        validate_msa(["A", "B", "C"], ["ACGT", "ACG", "ACGT"], gene="bad_len")

    # Ky tu phi sinh hoc (X, Z, chu so)
    for bad_seq in ("ACXGT", "ACZGT", "AC1GT"):
        with pytest.raises(ValueError):
            validate_msa(["A", "B", "C"], [bad_seq, "ACGGT", "ACGGT"], gene="bad_char")

    # Bao hoa dot bien JC69 (p = 1.0 >= 0.75) va K2P (1 - 2P - Q <= 0)
    msa_sat = MSA(gene="sat", labels=["A", "B", "C"], sequences=["AAAA", "CCCC", "AAAA"])
    with pytest.raises(ValueError):
        compute_distance_matrix(msa_sat, model="jc69", gap_mode="complete")
    with pytest.raises(ValueError):
        compute_distance_matrix(msa_sat, model="k2p", gap_mode="complete")
