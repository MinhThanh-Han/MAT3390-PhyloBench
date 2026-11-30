"""Kiem thu M3 (src/distances.py): cong thuc, ca bien, bao hoa va du lieu MSA that."""

import math
from pathlib import Path

import pytest

from src.distances import (
    GAP_MODES,
    MODELS,
    check_matrix,
    compare_sites,
    compute_distance_matrix,
    distance_matrix_from_file,
    jc69_from_p,
    k2p_from_PQ,
    pair_distance,
    pairwise_stats,
    to_phylip,
)
from src.interfaces import MSA, DistanceMatrix
from src.msa_io import read_msa

ROOT = Path(__file__).resolve().parents[1]
MSA_DIR = ROOT / "data_M1_tinsinh" / "data" / "msa"
GENES = ("MT-CYB", "COI", "16S", "HBB")


# ---------------------------------------------------------------- 1. dem vi tri
def test_compare_sites_counts_transitions_and_transversions():
    # A-A giong; A-G transition; A-C, A-T transversion
    c = compare_sites("AAAA", "AGCT")
    assert c == {"L": 4, "n_diff": 3, "n_ts": 1, "n_tv": 2}


def test_compare_sites_ct_is_transition():
    assert compare_sites("CT", "TC") == {"L": 2, "n_diff": 2, "n_ts": 2, "n_tv": 0}


def test_compare_sites_rejects_gap_and_N():
    with pytest.raises(ValueError, match="A/C/G/T"):
        compare_sites("AC-T", "ACGT")
    with pytest.raises(ValueError, match="A/C/G/T"):
        compare_sites("ACNT", "ACGT")


def test_compare_sites_L_zero_and_length_mismatch():
    with pytest.raises(ValueError, match="L = 0"):
        compare_sites("", "")
    with pytest.raises(ValueError, match="lech do dai"):
        compare_sites("ACG", "AC")


# 2. cong thuc
def test_p_distance_simple():
    assert pair_distance("ACGTACGTAC", "ACGTACGTAA", "p") == pytest.approx(0.1)


def test_jc69_hand_computed_value():
    # p = 0.1 -> D = -0.75 ln(1 - 0.4/3) = 0.107326
    assert jc69_from_p(0.1) == pytest.approx(-0.75 * math.log(1 - 0.4 / 3))
    assert jc69_from_p(0.1) == pytest.approx(0.107326, abs=1e-6)


def test_jc69_zero_is_positive_zero():
    d = jc69_from_p(0.0)
    assert d == 0.0 and math.copysign(1.0, d) == 1.0  # khong phai -0.0


@pytest.mark.parametrize("p", [0.75, 0.8, 1.0])
def test_jc69_saturation_raises(p):
    with pytest.raises(ValueError, match="bao hoa"):
        jc69_from_p(p)


def test_jc69_always_at_least_p():
    for p in (0.01, 0.1, 0.3, 0.5, 0.7):
        assert jc69_from_p(p) >= p


def test_k2p_hand_computed_value():
    # P = 0.1, Q = 0.05 -> -0.5 ln(0.75) - 0.25 ln(0.9) = 0.170181
    assert k2p_from_PQ(0.1, 0.05) == pytest.approx(0.170181, abs=1e-6)


def test_k2p_equals_jc69_when_transitions_are_one_third():
    # Khi P = p/3 va Q = 2p/3 (moi kieu thay the deu nhu nhau) thi K2P == JC69
    for p in (0.05, 0.2, 0.45):
        assert k2p_from_PQ(p / 3, 2 * p / 3) == pytest.approx(jc69_from_p(p))


def test_k2p_saturation_first_term():
    # "AAAA" vs "AGCT": P = 0.25, Q = 0.5 -> 1 - 2P - Q = 0
    with pytest.raises(ValueError, match="1 - 2P - Q"):
        pair_distance("AAAA", "AGCT", "k2p")


def test_k2p_saturation_second_term():
    # "AAAA" vs "CCAA": P = 0, Q = 0.5 -> 1 - 2Q = 0
    with pytest.raises(ValueError, match="1 - 2Q"):
        pair_distance("AAAA", "CCAA", "k2p")


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="khong ho tro"):
        pair_distance("ACGT", "ACGT", "tn93")


# 3. ma tran
TOY = MSA(
    gene="toy",
    labels=["A", "B", "C"],
    sequences=[
        "ACGTACGTAC",
        "ACGTACGTAA",   
        "AC-TACGTGC",   
    ],
)


def test_matrix_type_fields_and_shape():
    dm = compute_distance_matrix(TOY, model="p", gap_mode="pairwise")
    assert isinstance(dm, DistanceMatrix)
    assert dm.labels == ["A", "B", "C"]
    assert (dm.model, dm.gap_mode, dm.gene) == ("p", "pairwise", "toy")
    check_matrix(dm)


def test_complete_vs_pairwise_deletion():
    comp = compute_distance_matrix(TOY, model="p", gap_mode="complete")
    pair = compute_distance_matrix(TOY, model="p", gap_mode="pairwise")
    # A-B: pairwise dung ca 10 cot; complete bo cot 3 (gap o C) -> 9 cot
    assert pair.matrix[0][1] == pytest.approx(1 / 10)
    assert comp.matrix[0][1] == pytest.approx(1 / 9)
    # A-C: ca 2 che do deu chi con 9 cot
    assert pair.matrix[0][2] == pytest.approx(1 / 9) == comp.matrix[0][2]


def test_pairwise_stats_reports_L_per_pair():
    rows = {(r["taxon_i"], r["taxon_j"]): r for r in pairwise_stats(TOY, "pairwise")}
    assert rows[("A", "B")]["L"] == 10
    assert rows[("A", "C")]["L"] == 9


def test_saturation_error_names_the_pair():
    bad = MSA(gene="bad", labels=["X", "Y"], sequences=["AAAA", "CGTC"])
    with pytest.raises(ValueError, match=r"cap \(X, Y\)"):
        compute_distance_matrix(bad, model="jc69")


def test_invalid_gap_mode_rejected():
    with pytest.raises(ValueError, match="Che do gap"):
        compute_distance_matrix(TOY, gap_mode="partial")


def test_phylip_format():
    dm = compute_distance_matrix(TOY, model="p", gap_mode="pairwise")
    lines = to_phylip(dm).splitlines()
    assert lines[0].strip() == "3"
    assert lines[1].startswith("A         ")  # ten can trai 10 ky tu
    assert len(lines) == 4


#    4. du lieu MSA that (4 gen x 2 che do gap)
needs_data = pytest.mark.skipif(not MSA_DIR.exists(), reason="Chua co thu muc MSA cua M2")


@needs_data
@pytest.mark.parametrize("gene", GENES)
@pytest.mark.parametrize("gap_mode", GAP_MODES)
def test_real_msa_all_models(gene, gap_mode):
    mats = {m: distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", m, gap_mode) for m in MODELS}
    for dm in mats.values():
        assert dm.n_taxa == 6 and dm.gene == gene
        check_matrix(dm)
    n = 6
    for i in range(n):
        for j in range(n):
            p, jc = mats["p"].matrix[i][j], mats["jc69"].matrix[i][j]
            assert jc >= p - 1e-12  # hieu chinh JC69 khong bao gio nho hon p


@needs_data
@pytest.mark.parametrize("gene", ("MT-CYB", "COI", "16S"))
def test_real_mito_closest_pair_is_human_chimp(gene):
    dm = distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", "k2p", "pairwise")
    pairs = [(dm.matrix[i][j], {dm.labels[i], dm.labels[j]}) for i in range(6) for j in range(i + 1, 6)]
    assert min(pairs, key=lambda x: x[0])[1] == {"Homo_sap", "Pan_tro"}


@needs_data
def test_real_hbb_human_chimp_one_difference():
    # PIPELINE.md: Homo_sap - Pan_tro khac 1/444 bp o HBB
    rows = {(r["taxon_i"], r["taxon_j"]): r
            for r in pairwise_stats(read_msa(MSA_DIR / "HBB.fasta"), "pairwise")}
    r = rows[("Homo_sap", "Pan_tro")]
    assert (r["n_diff"], r["L"]) == (1, 444)
    # complete deletion bo dung cot khac biet do -> khoang cach bang 0
    comp = distance_matrix_from_file(MSA_DIR / "HBB.fasta", "p", "complete")
    i, j = comp.labels.index("Homo_sap"), comp.labels.index("Pan_tro")
    assert comp.matrix[i][j] == 0.0
