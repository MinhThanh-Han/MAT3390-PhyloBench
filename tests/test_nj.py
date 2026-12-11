"""Kiem thu Module M4 (src/nj.py): Neighbor-Joining."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from src.compare_tools import run_biopython_nj
from src.distances import distance_matrix_from_file
from src.interfaces import DistanceMatrix, TreeResult
from src.metrics import compare_trees, robinson_foulds
from src.newick import TreeNode, pairwise_distances, parse_newick, to_newick
from src.nj import (
    branch_lengths_to_new_node,
    compute_q,
    compute_r,
    format_logs,
    run_nj,
    select_pair,
    three_point_lengths,
    validate_distance_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
MSA_DIR = ROOT / "data_M1_tinsinh" / "data" / "msa"
GENES = ("MT-CYB", "COI", "16S", "HBB")

# Vi du 4 loai, Muc 4 PIPELINE.md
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

# Ma tran 4 loai sinh nhanh am o NJ (tim bang tim kiem ngau nhien, tinh tay o duoi)
DM_NEG = DistanceMatrix(
    labels=["A", "B", "C", "D"],
    matrix=[
        [0.0, 7.0, 7.0, 1.0],
        [7.0, 0.0, 5.0, 9.0],
        [7.0, 5.0, 0.0, 8.0],
        [1.0, 9.0, 8.0, 0.0],
    ],
    model="p",
    gap_mode="complete",
    gene="negative_case",
)


def _dm_from_tree(tree: TreeNode, labels: list[str]) -> DistanceMatrix:
    """Ma tran cong tinh hoan hao: khoang cach doc cay giua moi cap la."""
    d = pairwise_distances(tree)
    n = len(labels)
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            v = d.get((labels[i], labels[j]), d.get((labels[j], labels[i])))
            m[i][j] = m[j][i] = v
    return DistanceMatrix(labels=labels, matrix=m, model="p", gap_mode="complete", gene="additive")


def _random_tree(labels: list[str], rng: random.Random) -> TreeNode:
    """Cay nhi phan ngau nhien voi do dai nhanh duong trong [0.05, 2]."""
    pool = [TreeNode(name=lb, branch_length=rng.uniform(0.05, 2.0)) for lb in labels]
    while len(pool) > 2:
        a = pool.pop(rng.randrange(len(pool)))
        b = pool.pop(rng.randrange(len(pool)))
        pool.append(TreeNode(children=[a, b], branch_length=rng.uniform(0.05, 2.0)))
    return TreeNode(children=pool)


def _edge_lengths(res: TreeResult) -> dict[tuple[str, str], float]:
    return {(p, c): length for p, c, length in res.edges}


# 1. Cong thuc tung buoc

def test_compute_r_and_q_on_example():
    r = compute_r(DM_4.matrix)
    assert r == [19.0, 29.0, 19.0, 31.0]
    Q = compute_q(DM_4.matrix, r)
    assert Q[0][1] == Q[2][3] == -36.0
    assert Q[0][2] == -30.0 and Q[0][3] == -32.0
    assert all(Q[i][j] == Q[j][i] for i in range(4) for j in range(4))


def test_select_pair_breaks_tie_by_smallest_index():
    Q = compute_q(DM_4.matrix, compute_r(DM_4.matrix))
    assert select_pair(Q) == (0, 1)  # (A,B) va (C,D) cung -36 -> chon (A,B)


def test_branch_length_and_three_point_formulas():
    r = compute_r(DM_4.matrix)
    assert branch_lengths_to_new_node(DM_4.matrix, r, 0, 1) == (0.5, 5.5)
    # Ba nut cuoi u, C, D voi D(u,C)=3, D(u,D)=9, D(C,D)=7
    assert three_point_lengths(3.0, 9.0, 7.0) == (2.5, 0.5, 6.5)

# 2. Vi du 4 loai Muc 4 PIPELINE.md

def test_example_4_taxa_matches_pipeline():
    res = run_nj(DM_4)
    assert isinstance(res, TreeResult)
    assert res.method == "nj"
    assert robinson_foulds(res.newick, "((A,B),(C,D));")["rf"] == 0

    lengths = _edge_lengths(res)
    assert lengths[("U1", "A")] == pytest.approx(0.5)
    assert lengths[("U1", "B")] == pytest.approx(5.5)
    assert lengths[("V", "C")] == pytest.approx(0.5)
    assert lengths[("V", "D")] == pytest.approx(6.5)
    assert lengths[("V", "U1")] == pytest.approx(2.5)  # nhanh trong

    assert res.e_fm == pytest.approx(0.023729, abs=1e-6)
    assert res.n_negative_branches == 0
    # Cung khoang cach doc cay voi Newick NJ dung o M8
    assert compare_trees(res.newick, NWK_4_NJ)["max_pairwise_dist_diff"] == pytest.approx(0.0, abs=1e-12)
    d_hat = pairwise_distances(parse_newick(res.newick))
    assert d_hat[("A", "C")] == pytest.approx(3.5)
    assert d_hat[("B", "D")] == pytest.approx(14.5)


def test_example_4_taxa_logs():
    res = run_nj(DM_4)
    assert len(res.logs) == 2  # 1 vong lap + buoc 3 nut cuoi
    first = res.logs[0]
    assert first["r"] == {"A": 19.0, "B": 29.0, "C": 19.0, "D": 31.0}
    assert first["pair"] == ("A", "B")
    assert first["q_min"] == -36.0
    assert len(first["Q"]) == 4 and all(len(row) == 4 for row in first["Q"])
    assert first["dist_to_new_node"] == {"C": 3.0, "D": 9.0}
    assert res.logs[-1]["final"] is True
    text = format_logs(res)
    assert "Chon (A, B)" in text and "Buoc cuoi" in text


def test_three_taxa_star_tree():
    dm = DistanceMatrix(["X", "Y", "Z"], [[0, 3, 4], [3, 0, 5], [4, 5, 0]], "p", "complete")
    res = run_nj(dm)
    lengths = _edge_lengths(res)
    assert lengths[("V", "X")] == pytest.approx(1.0)
    assert lengths[("V", "Y")] == pytest.approx(2.0)
    assert lengths[("V", "Z")] == pytest.approx(3.0)
    assert len(res.logs) == 1 and res.logs[0]["final"] is True

# 3. Ma tran cong tinh hoan hao: khoi phuc dung 100% topology va do dai nhanh

@pytest.mark.parametrize("n_taxa", [4, 5, 6, 7, 8, 10, 12])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_additive_matrix_recovers_tree(n_taxa: int, seed: int):
    rng = random.Random(seed * 100 + n_taxa)
    labels = [f"T{k}" for k in range(n_taxa)]
    true_tree = _random_tree(labels, rng)
    dm = _dm_from_tree(true_tree, labels)

    res = run_nj(dm)
    # Topology dung 100%
    assert robinson_foulds(res.newick, to_newick(true_tree))["rf"] == 0
    # Do dai nhanh dung: moi khoang cach doc cay (tinh tu edges, chua lam tron) trung
    # ma tran dau vao; voi nhanh duong, ma tran cong tinh xac dinh duy nhat cay va do dai nhanh
    d_edges = _path_lengths_from_edges(res.edges, labels)
    for i in range(n_taxa):
        for j in range(i + 1, n_taxa):
            assert d_edges[(labels[i], labels[j])] == pytest.approx(dm.matrix[i][j], abs=1e-9)
    # Newick (lam tron 10 chu so co nghia o M7) van khop toi ~1e-8
    assert compare_trees(res.newick, to_newick(true_tree))["max_pairwise_dist_diff"] < 1e-8
    assert res.e_fm == pytest.approx(0.0, abs=1e-15)
    assert res.n_negative_branches == 0
    assert len(res.edges) == 2 * n_taxa - 3
    total_true = sum(
        node.branch_length or 0.0 for node in _iter_nodes(true_tree) if node is not true_tree
    )
    # Goc cua cay that la nut bac 2 nen 2 nhanh cua goc gop thanh 1 nhanh cay khong goc
    assert sum(length for _, _, length in res.edges) == pytest.approx(total_true)


def _path_lengths_from_edges(edges, labels):
    adj: dict[str, list[tuple[str, float]]] = {}
    for p, c, length in edges:
        adj.setdefault(p, []).append((c, length))
        adj.setdefault(c, []).append((p, length))
    out = {}
    for src in labels:
        dist = {src: 0.0}
        stack = [src]
        while stack:
            u = stack.pop()
            for v, length in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + length
                    stack.append(v)
        for dst in labels:
            out[(src, dst)] = dist[dst]
    return out


def _iter_nodes(node: TreeNode):
    yield node
    for child in node.children:
        yield from _iter_nodes(child)

# 4. Ca bien: nhanh am (giu nguyen, khong cat ve 0)

def test_negative_branch_is_kept_and_counted():
    # r = (15, 21, 20, 18); Q(A,D) = Q(B,C) = -31 -> chon (A,D)
    # d(A,u) = 1/2 + (15 - 18)/4 = -0.25 < 0
    res = run_nj(DM_NEG)
    assert res.logs[0]["pair"] == ("A", "D")
    lengths = _edge_lengths(res)
    assert lengths[("U1", "A")] == pytest.approx(-0.25)
    assert lengths[("U1", "D")] == pytest.approx(1.25)
    assert res.n_negative_branches == 1
    assert ":-0.25" in res.newick
    # Biopython cung giu nhanh am: cung cay, cung khoang cach doc cay
    bio = run_biopython_nj(DM_NEG)
    cmp = compare_trees(res.newick, bio.newick)
    assert cmp["rf"] == 0
    assert cmp["max_pairwise_dist_diff"] < 1e-9


def test_zero_distance_pair_is_supported():
    # Hai loai trung hoan toan (nhu Homo_sap - Pan_tro o HBB complete)
    dm = DistanceMatrix(
        ["A", "B", "C", "D"],
        [[0, 0, 3, 4], [0, 0, 3, 4], [3, 3, 0, 5], [4, 4, 5, 0]],
        "p", "complete",
    )
    res = run_nj(dm)
    assert math.isfinite(res.e_fm)
    assert robinson_foulds(res.newick, "((A,B),(C,D));")["rf"] == 0


# 5. Dau vao loi


@pytest.mark.parametrize(
    "labels, matrix, msg",
    [
        (["A", "B"], [[0, 1], [1, 0]], "it nhat 3"),
        (["A", "A", "C"], [[0, 1, 2], [1, 0, 3], [2, 3, 0]], "trung lap"),
        (["A", "B", "C"], [[0, 1, 2], [1, 0, 3]], "kich thuoc"),
        (["A", "B", "C"], [[0, 1, 2], [1, 0, 3], [2, 4, 0]], "doi xung"),
        (["A", "B", "C"], [[0, -1, 2], [-1, 0, 3], [2, 3, 0]], "< 0"),
        (["A", "B", "C"], [[1, 1, 2], [1, 0, 3], [2, 3, 0]], "Duong cheo"),
        (["A", "B", "C"], [[0, float("nan"), 2], [float("nan"), 0, 3], [2, 3, 0]], "huu han"),
        (["A", "B", "C"], [[0, float("inf"), 2], [float("inf"), 0, 3], [2, 3, 0]], "huu han"),
    ],
)
def test_invalid_matrix_raises(labels, matrix, msg):
    dm = DistanceMatrix(labels=labels, matrix=matrix, model="p", gap_mode="complete")
    with pytest.raises(ValueError, match=msg):
        validate_distance_matrix(dm)
    with pytest.raises(ValueError):
        run_nj(dm)

# 6. Du lieu that: 4 gen x 3 mo hinh x 2 che do gap, doi chieu Biopython

@pytest.mark.parametrize("gene", GENES)
@pytest.mark.parametrize("model", ["p", "jc69", "k2p"])
@pytest.mark.parametrize("gap_mode", ["complete", "pairwise"])
def test_real_genes_match_biopython(gene: str, model: str, gap_mode: str):
    dm = distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", model=model, gap_mode=gap_mode)
    res = run_nj(dm)

    assert sorted(parse_newick(res.newick).leaves()) == sorted(dm.labels)
    assert len(res.edges) == 2 * dm.n_taxa - 3
    assert len(res.logs) == dm.n_taxa - 2  # (n - 3) vong lap + buoc 3 nut cuoi
    assert res.n_negative_branches == sum(1 for *_, length in res.edges if length < -1e-12)
    assert res.runtime_ms >= 0.0
    assert res.e_fm is not None and math.isfinite(res.e_fm)

    bio = run_biopython_nj(dm)
    cmp = compare_trees(res.newick, bio.newick)
    assert cmp["rf"] == 0
    assert cmp["max_pairwise_dist_diff"] < 1e-6
