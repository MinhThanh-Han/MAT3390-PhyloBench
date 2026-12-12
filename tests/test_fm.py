"""Unit tests cho module M5 (`src/fm.py`)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest

from src.distances import distance_matrix_from_file
from src.fm import (
    _build_fitted_tree,
    _fit_tree_wls_prepared,
    _insert_taxon_on_edge,
    _iter_edge_paths,
    _prepare_distance_data,
    _tree_to_undirected_structure,
    fit_tree_wls,
    generate_unrooted_trees,
    run_fm,
)
from src.interfaces import DistanceMatrix, TreeResult
from src.metrics import count_negative_branches, evaluate_wls_fit, robinson_foulds
from src.newick import TreeNode, extract_bipartitions, pairwise_distances, parse_newick

MSA_DIR = ROOT_DIR / "data_M1_tinsinh" / "data" / "msa"

# Vi du 4 loai Muc 4 PIPELINE.md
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
    gene="section4_example",
)


def _count_edges(node: TreeNode) -> int:
    """Dem so canh (= so nut khac goc) cua cay TreeNode."""
    return sum(1 + _count_edges(child) for child in node.children)


def _dm_from_tree(newick: str, labels: list[str], gene: str = "additive") -> DistanceMatrix:
    """Tao ma tran khoang cach cong tinh hoan hao tu mot cay co do dai nhanh."""
    tree = parse_newick(newick)
    pw = pairwise_distances(tree)
    n = len(labels)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            u, v = labels[i], labels[j]
            d = pw[(u, v)] if (u, v) in pw else pw[(v, u)]
            mat[i][j] = mat[j][i] = d
    return DistanceMatrix(
        labels=labels,
        matrix=mat,
        model="p",
        gap_mode="complete",
        gene=gene,
    )


# ---------------------------------------------------------------------------
# 1. Tests for _iter_edge_paths, _insert_taxon_on_edge & generate_unrooted_trees
# ---------------------------------------------------------------------------


def test_iter_edge_paths_lists_all_edges() -> None:
    tree_3 = TreeNode(children=[TreeNode(name="A"), TreeNode(name="B"), TreeNode(name="C")])
    paths_3 = _iter_edge_paths(tree_3)
    assert paths_3 == [(0,), (1,), (2,)]

    tree_4 = parse_newick("(A,B,(C,D));")
    paths_4 = _iter_edge_paths(tree_4)
    assert len(paths_4) == 5
    assert paths_4 == [(0,), (1,), (2,), (2, 0), (2, 1)]


def test_insert_taxon_on_edge_clones_and_splits_edge() -> None:
    base = TreeNode(children=[TreeNode(name="A"), TreeNode(name="B"), TreeNode(name="C")])
    inserted = _insert_taxon_on_edge(base, (2,), "D")

    # Khong lam bien doi cay goc
    assert sorted(base.leaves()) == ["A", "B", "C"]
    assert _count_edges(base) == 3

    # Cay moi co them 1 la va tang them 2 canh (3 -> 5)
    assert sorted(inserted.leaves()) == ["A", "B", "C", "D"]
    assert _count_edges(inserted) == 5
    splits = extract_bipartitions(inserted, include_trivial=False)
    assert frozenset({frozenset({"A", "B"}), frozenset({"C", "D"})}) in splits


def test_generate_unrooted_trees_counts() -> None:
    expected = {3: 1, 4: 3, 5: 15, 6: 105, 7: 945}
    for n, expected_count in expected.items():
        labels = [f"T{i}" for i in range(1, n + 1)]
        trees = generate_unrooted_trees(labels)
        assert len(trees) == expected_count


def test_generate_unrooted_trees_unique_topologies_and_edges() -> None:
    for n in (4, 5, 6):
        labels = [f"T{i}" for i in range(1, n + 1)]
        trees = generate_unrooted_trees(labels)
        seen_topologies = set()

        for tree in trees:
            assert len(tree.children) == 3
            assert _count_edges(tree) == 2 * n - 3
            assert sorted(tree.leaves()) == sorted(labels)
            splits = frozenset(extract_bipartitions(tree, include_trivial=False))
            assert len(splits) == n - 3
            seen_topologies.add(splits)

        assert len(seen_topologies) == len(trees)


def test_generate_unrooted_trees_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        generate_unrooted_trees(["A", "B"])
    with pytest.raises(ValueError):
        generate_unrooted_trees(["A", "", "C"])
    with pytest.raises(ValueError):
        generate_unrooted_trees(["A", "B", "A"])


# ---------------------------------------------------------------------------
# 2. Tests for WLS/NNLS helpers & fit_tree_wls
# ---------------------------------------------------------------------------


def test_prepare_distance_data_shapes_and_eps_clamp() -> None:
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
        gene="zero_pair",
    )
    pair_i, pair_j, d_obs, d_tilde, inv_d, b_weighted = _prepare_distance_data(dm_zero, eps=1e-6)
    assert len(pair_i) == 6 and len(pair_j) == 6
    assert d_obs[0] == 0.0
    assert d_tilde[0] == pytest.approx(1e-6)
    assert inv_d[0] == pytest.approx(1e6)
    assert b_weighted[0] == pytest.approx(0.0)
    assert b_weighted[1] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        _prepare_distance_data(dm_zero, eps=0.0)


def test_tree_to_undirected_structure_suppresses_degree2_root() -> None:
    rooted = parse_newick("((A,B),(C,D));")
    adj, orig_names, leaf_id_set, center_id, edge_pairs, side, node_labels = (
        _tree_to_undirected_structure(rooted, ["A", "B", "C", "D"])
    )
    assert len(edge_pairs) == 5
    assert side.shape == (4, 5)
    assert len(leaf_id_set) == 4
    assert center_id in adj and center_id not in leaf_id_set
    assert all(len(adj[nid]) != 2 for nid in adj if nid not in leaf_id_set)
    assert set(node_labels[nid] for nid in leaf_id_set) == {"A", "B", "C", "D"}

    with pytest.raises(ValueError):
        _tree_to_undirected_structure(rooted, ["A", "B", "C", "E"])


def test_build_fitted_tree_preserves_branch_lengths() -> None:
    tree = parse_newick("(A,B,(C,D));")
    adj, orig_names, _, center_id, edge_pairs, _, _ = _tree_to_undirected_structure(
        tree, ["A", "B", "C", "D"]
    )
    edge_map: dict[tuple[int, int], float] = {}
    for idx, (u, v) in enumerate(edge_pairs, start=1):
        w = float(idx)
        edge_map[(u, v)] = w
        edge_map[(v, u)] = w

    rebuilt = _build_fitted_tree(adj, orig_names, center_id, edge_map)
    assert sorted(rebuilt.leaves()) == ["A", "B", "C", "D"]
    assert _count_edges(rebuilt) == 5
    dists = pairwise_distances(rebuilt)
    assert all(val > 0.0 for val in dists.values())


def test_fit_tree_wls_prepared_matches_section4() -> None:
    pair_i, pair_j, d_obs, d_tilde, inv_d, b_weighted = _prepare_distance_data(DM_SECTION4, eps=1e-6)
    res = _fit_tree_wls_prepared(
        parse_newick("(A,B,(C,D));"),
        DM_SECTION4.labels,
        pair_i,
        pair_j,
        d_obs,
        d_tilde,
        inv_d,
        b_weighted,
        non_negative=False,
    )
    assert res.e_fm == pytest.approx(0.010363, abs=1e-5)
    assert res.n_negative_branches == 0
    assert len(res.edges) == 5


def test_fit_tree_wls_section4_exact_values() -> None:
    unrooted_tree = parse_newick("(A,B,(C,D));")
    rooted_tree = parse_newick("((A,B),(C,D));")

    res_unrooted = fit_tree_wls(unrooted_tree, DM_SECTION4, non_negative=False)
    res_rooted = fit_tree_wls(rooted_tree, DM_SECTION4, non_negative=False)

    assert isinstance(res_unrooted, TreeResult)
    assert res_unrooted.method == "fm"
    assert len(res_unrooted.edges) == 5
    assert res_unrooted.n_negative_branches == 0

    # 5 do dai nhanh [0.7927, 5.2073, 0.7487, 6.2513, 2.3756]
    leaf_branch: dict[str, float] = {}
    internal_branch: list[float] = []
    taxa = set(DM_SECTION4.labels)
    for u, v, length in res_unrooted.edges:
        if u in taxa:
            leaf_branch[u] = length
        elif v in taxa:
            leaf_branch[v] = length
        else:
            internal_branch.append(length)

    assert leaf_branch["A"] == pytest.approx(0.7927, abs=1e-4)
    assert leaf_branch["B"] == pytest.approx(5.2073, abs=1e-4)
    assert leaf_branch["C"] == pytest.approx(0.7487, abs=1e-4)
    assert leaf_branch["D"] == pytest.approx(6.2513, abs=1e-4)
    assert len(internal_branch) == 1
    assert internal_branch[0] == pytest.approx(2.3756, abs=1e-4)

    # d_hat(A, C) ~= 3.9171 va E_FM ~= 0.010363
    fitted_dists = pairwise_distances(parse_newick(res_unrooted.newick))
    assert fitted_dists[("A", "C")] == pytest.approx(3.9171, abs=1e-4)
    assert res_unrooted.e_fm == pytest.approx(0.010363, abs=1e-5)

    # %SD (mau so C(4,2) - 5 = 1) va %SD_PHYLIP (mau so C(4,2) - 1 = 5)
    assert res_unrooted.percent_sd == pytest.approx(
        100.0 * math.sqrt(res_unrooted.e_fm / 1.0), rel=1e-9
    )
    assert res_unrooted.percent_sd_phylip == pytest.approx(
        100.0 * math.sqrt(res_unrooted.e_fm / 5.0), rel=1e-9
    )

    # Khop voi evaluate_wls_fit trong src/metrics.py va bat bien voi cay co goc (M6 Hybrid)
    metric_fit = evaluate_wls_fit(res_unrooted.newick, DM_SECTION4)
    assert res_unrooted.e_fm == pytest.approx(metric_fit["e_fm"], abs=1e-7)
    assert res_rooted.e_fm == pytest.approx(res_unrooted.e_fm, abs=1e-12)


def test_fit_tree_wls_additive_matrix_zero_error() -> None:
    labels = ["A", "B", "C", "D", "E"]
    true_newick = "((A:0.12,B:0.25):0.08,(C:0.15,(D:0.09,E:0.31):0.11):0.05);"
    dm = _dm_from_tree(true_newick, labels)

    res = fit_tree_wls(parse_newick(true_newick), dm, non_negative=False)
    assert res.e_fm == pytest.approx(0.0, abs=1e-12)
    assert res.percent_sd == pytest.approx(0.0, abs=1e-9)
    assert res.percent_sd_phylip == pytest.approx(0.0, abs=1e-9)
    assert res.n_negative_branches == 0

    fitted_dists = pairwise_distances(parse_newick(res.newick))
    true_dists = pairwise_distances(parse_newick(true_newick))
    for pair, val in true_dists.items():
        assert fitted_dists[pair] == pytest.approx(val, abs=1e-9)


def test_fit_tree_wls_nnls_prevents_negative_branches() -> None:
    # Topology sai ((A,C),(B,D)) tren DM_SECTION4 gay nhanh trong am o WLS khong rang buoc
    wrong_topology = parse_newick("((A,C),(B,D));")

    res_wls = fit_tree_wls(wrong_topology, DM_SECTION4, non_negative=False)
    res_nnls = fit_tree_wls(wrong_topology, DM_SECTION4, non_negative=True)

    assert res_wls.method == "fm"
    assert res_wls.n_negative_branches > 0
    assert res_nnls.method == "fm_nnls"
    assert res_nnls.n_negative_branches == 0
    assert count_negative_branches(res_nnls.newick) == 0
    assert all(length >= 0.0 for _, _, length in res_nnls.edges)
    assert res_nnls.e_fm is not None and res_wls.e_fm is not None
    assert res_nnls.e_fm >= res_wls.e_fm - 1e-12


def test_fit_tree_wls_zero_distance_no_div_zero() -> None:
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
        gene="zero_pair",
    )
    tree = parse_newick("((A,B),(C,D));")

    res_wls = fit_tree_wls(tree, dm_zero, non_negative=False, eps=1e-6)
    res_nnls = fit_tree_wls(tree, dm_zero, non_negative=True, eps=1e-6)

    assert res_wls.e_fm is not None and math.isfinite(res_wls.e_fm)
    assert res_wls.e_fm == pytest.approx(0.0, abs=1e-10)
    assert res_nnls.e_fm is not None and math.isfinite(res_nnls.e_fm)
    assert res_nnls.n_negative_branches == 0
    assert all(length >= 0.0 for _, _, length in res_nnls.edges)


def test_fit_tree_wls_invalid_inputs() -> None:
    tree = parse_newick("((A,B),(C,E));")
    with pytest.raises(ValueError):
        fit_tree_wls(tree, DM_SECTION4)
    with pytest.raises(ValueError):
        fit_tree_wls(parse_newick("((A,B),(C,D));"), DM_SECTION4, eps=0.0)


# ---------------------------------------------------------------------------
# 3. Tests for run_fm (exhaustive search & Top-K ranking)
# ---------------------------------------------------------------------------


def test_run_fm_section4_optimal_and_ranking() -> None:
    best, top_trees = run_fm(DM_SECTION4, non_negative=False, top_k=10)

    assert len(top_trees) == 3  # (2*4 - 5)!! = 3
    assert best is top_trees[0]
    assert best.method == "fm"
    assert best.runtime_ms >= 0.0
    assert best.logs and best.logs[0]["n_trees_evaluated"] == 3

    # Xep hang tang dan theo E_FM
    e_values = [t.e_fm for t in top_trees]
    assert all(e is not None for e in e_values)
    assert e_values == sorted(e_values)  # type: ignore[type-var]

    # Cay toi uu phai la ((A,B),(C,D))
    rf = robinson_foulds(best.newick, "((A,B),(C,D));")
    assert rf["rf"] == 0
    assert rf["same_topology"] is True

    # Khop dung E_FM, d_hat(A, C) va 5 do dai nhanh Muc 4 PIPELINE.md
    assert best.e_fm == pytest.approx(0.010363, abs=1e-5)
    fitted_dists = pairwise_distances(parse_newick(best.newick))
    assert fitted_dists[("A", "C")] == pytest.approx(3.9171, abs=1e-4)

    branch_lengths_sorted = sorted(length for _, _, length in best.edges)
    expected_sorted = sorted([0.7927, 5.2073, 0.7487, 6.2513, 2.3756])
    assert branch_lengths_sorted == pytest.approx(expected_sorted, abs=1e-4)


def test_run_fm_additive_5_taxa_recovers_exact_tree() -> None:
    labels = ["A", "B", "C", "D", "E"]
    true_newick = "((A:0.12,B:0.25):0.08,(C:0.15,(D:0.09,E:0.31):0.11):0.05);"
    dm = _dm_from_tree(true_newick, labels)

    best, top_10 = run_fm(dm, non_negative=False, top_k=10)
    assert len(top_10) == 10
    assert best.logs[0]["n_trees_evaluated"] == 15
    assert best.e_fm == pytest.approx(0.0, abs=1e-12)
    assert robinson_foulds(best.newick, true_newick)["same_topology"] is True


def test_run_fm_hbb_complete_deletion_zero_distance_and_nnls() -> None:
    hbb_path = MSA_DIR / "HBB.fasta"
    if not hbb_path.exists():
        pytest.skip("Chua co file data_M1_tinsinh/data/msa/HBB.fasta")

    dm = distance_matrix_from_file(hbb_path, model="k2p", gap_mode="complete", gene="HBB")
    i_homo = dm.labels.index("Homo_sap")
    i_pan = dm.labels.index("Pan_tro")
    assert dm.matrix[i_homo][i_pan] == 0.0

    best_wls, top_wls = run_fm(dm, non_negative=False, top_k=10, eps=1e-6)
    best_nnls, top_nnls = run_fm(dm, non_negative=True, top_k=10, eps=1e-6)

    assert len(top_wls) == 10
    assert len(top_nnls) == 10
    assert best_wls.logs[0]["n_trees_evaluated"] == 105
    assert math.isfinite(best_wls.e_fm or math.nan)
    assert math.isfinite(best_nnls.e_fm or math.nan)
    assert best_nnls.method == "fm_nnls"
    assert best_nnls.n_negative_branches == 0
    assert all(t.n_negative_branches == 0 for t in top_nnls)
    assert all(length >= 0.0 for t in top_nnls for _, _, length in t.edges)
    assert best_nnls.e_fm >= best_wls.e_fm - 1e-12  # type: ignore[operator]


def test_run_fm_real_4_genes_complete_pipeline() -> None:
    if not MSA_DIR.exists():
        pytest.skip("Chua co du lieu MSA M2")

    for gene in ("MT-CYB", "COI", "16S", "HBB"):
        dm = distance_matrix_from_file(
            MSA_DIR / f"{gene}.fasta", model="k2p", gap_mode="complete", gene=gene
        )
        best, top_10 = run_fm(dm, non_negative=True, top_k=10)
        assert len(top_10) == 10
        assert len(best.edges) == 9  # 2*6 - 3
        assert best.e_fm is not None and best.e_fm >= 0.0
        assert best.percent_sd is not None and best.percent_sd >= 0.0
        assert best.percent_sd_phylip is not None and best.percent_sd_phylip >= 0.0
        assert best.n_negative_branches == 0
        e_vals = [t.e_fm for t in top_10]
        assert e_vals == sorted(e_vals)  # type: ignore[type-var]
