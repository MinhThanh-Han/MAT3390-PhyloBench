"""Module M5: Thuat toan Fitch-Margoliash (FM) vet can (2n - 5)!! cay nhi phan khong goc.

Cung cap:
- `generate_unrooted_trees`: sinh toan bo (2n - 5)!! cay nhi phan khong goc.
- `fit_tree_wls`: uoc luong do dai nhanh bang WLS hoac NNLS (d >= 0) cho mot cay bat ky
  (duoc M6 Hybrid tai su dung truc tiep).
- `run_fm`: vet can toan bo cay, xep hang theo E_FM va tra ve cay toi uu + Top top_k.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear, nnls

from .interfaces import DistanceMatrix, TreeResult
from .newick import TreeNode, to_newick

_NEG_TOL = -1e-12


# ---------------------------------------------------------------------------
# 1. Exhaustive unrooted binary tree generation: (2n - 5)!! topologies
# ---------------------------------------------------------------------------


def _iter_edge_paths(
    node: TreeNode, prefix: tuple[int, ...] = ()
) -> list[tuple[int, ...]]:
    """Liet ke toan bo canh (parent -> child) duoi dang duong di chi so tu goc."""
    paths: list[tuple[int, ...]] = []
    for idx, child in enumerate(node.children):
        path = prefix + (idx,)
        paths.append(path)
        paths.extend(_iter_edge_paths(child, path))
    return paths


def _insert_taxon_on_edge(
    tree: TreeNode, edge_path: tuple[int, ...], taxon: str
) -> TreeNode:
    """Tao ban sao cay va chen loai moi vao giua canh chi dinh boi edge_path."""
    cloned = tree.copy()
    parent = cloned
    for idx in edge_path[:-1]:
        parent = parent.children[idx]

    last_idx = edge_path[-1]
    target = parent.children[last_idx]
    parent.children[last_idx] = TreeNode(
        children=[target, TreeNode(name=taxon)]
    )
    return cloned


def generate_unrooted_trees(labels: list[str]) -> list[TreeNode]:
    """Sinh toan bo (2n - 5)!! cay nhi phan khong goc bang cach chen dan loai thu k.

    Quy uoc bieu dien bang TreeNode:
    - Nut goc co dung 3 con (bac 3); moi nut trong khac co dung 2 con (bac 3 vo huong).
    - Moi nut khac goc ung 1-1 voi mot canh -> luon co dung 2n - 3 canh.
    """
    n = len(labels)
    if n < 3:
        raise ValueError("Can it nhat 3 loai de sinh cay nhi phan khong goc.")
    if any(not label or not label.strip() for label in labels):
        raise ValueError("Ten loai khong duoc rong.")
    if len(set(labels)) != n:
        raise ValueError("Danh sach nhan loai bi trung lap.")

    # Cay co so voi 3 loai dau: (labels[0], labels[1], labels[2]) co 3 canh
    trees: list[TreeNode] = [
        TreeNode(
            children=[
                TreeNode(name=labels[0]),
                TreeNode(name=labels[1]),
                TreeNode(name=labels[2]),
            ]
        )
    ]

    # Chen lan luot loai thu k (k = 4..n) vao tung canh cua moi cay (k - 1) loai
    for taxon in labels[3:]:
        next_trees: list[TreeNode] = []
        for tree in trees:
            for edge_path in _iter_edge_paths(tree):
                next_trees.append(_insert_taxon_on_edge(tree, edge_path, taxon))
        trees = next_trees

    return trees


# ---------------------------------------------------------------------------
# 2. Design matrix construction & WLS / NNLS branch-length fitting
# ---------------------------------------------------------------------------


def _prepare_distance_data(
    dm: DistanceMatrix, eps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kiem tra DistanceMatrix + eps va trich xuat vector khoang cach cap + trong so."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps phai la so duong huu han, nhan duoc {eps}.")

    n = dm.n_taxa
    if n < 3:
        raise ValueError("Can it nhat 3 loai de khop cay Fitch-Margoliash.")
    if any(not lb or not lb.strip() for lb in dm.labels):
        raise ValueError("Ten loai trong DistanceMatrix khong duoc rong.")
    if len(set(dm.labels)) != n:
        raise ValueError("DistanceMatrix chua nhan loai bi trung lap.")

    mat = np.asarray(dm.matrix, dtype=np.float64)
    if mat.shape != (n, n):
        raise ValueError(f"Ma tran khoang cach phai vuong {n}x{n}, nhan duoc {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Ma tran khoang cach chua gia tri NaN hoac Inf.")
    if np.any(mat < _NEG_TOL):
        raise ValueError("Ma tran khoang cach khong duoc chua gia tri am.")
    if not np.allclose(mat, mat.T, atol=1e-9, rtol=1e-9):
        raise ValueError("Ma tran khoang cach phai doi xung.")
    if np.any(np.abs(np.diag(mat)) > 1e-9):
        raise ValueError("Duong cheo ma tran khoang cach phai bang 0.")

    pair_i, pair_j = np.triu_indices(n, k=1)
    d_obs = np.maximum(mat[pair_i, pair_j], 0.0)
    d_tilde = np.maximum(d_obs, eps)
    inv_d = 1.0 / d_tilde
    b_weighted = d_obs * inv_d  # sqrt(W) * D
    return pair_i, pair_j, d_obs, d_tilde, inv_d, b_weighted


def _tree_to_undirected_structure(
    tree: TreeNode, expected_labels: list[str]
) -> tuple[
    dict[int, list[int]],
    dict[int, str | None],
    set[int],
    int,
    list[tuple[int, int]],
    np.ndarray,
    dict[int, str],
]:
    """Chuyen TreeNode bat ky (co goc hoac khong goc) thanh do thi vo huong khong nut bac 2.

    Tra ve:
    - adj: danh sach ke cua do thi vo huong sau khi triet tieu nut trong bac 2.
    - orig_names: ten nut goc ban dau (dung khi tai tao TreeNode -> Newick).
    - leaf_id_set: tap ID cua cac nut la.
    - center_id: nut chon lam goc DFS de dinh huong canh.
    - edge_pairs: danh sach (parent_id, child_id) cua m canh.
    - side: mang bool (n, m), side[i, e] = True neu la thu i nam trong cay con cua canh e.
    - node_labels: anh xa ID -> ten nut (la giu ten loai; nut trong an danh dat I0, I1, ...).
    """
    adj: dict[int, list[int]] = {}
    orig_names: dict[int, str | None] = {}
    leaf_ids: dict[str, int] = {}
    next_id = 0

    def add_node(node: TreeNode, parent_id: int | None) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        adj[nid] = []
        orig_names[nid] = node.name
        if node.is_leaf:
            if not node.name:
                raise ValueError("Nut la trong cay phai co ten khac rong.")
            if node.name in leaf_ids:
                raise ValueError(f"Ten loai bi trung lap trong cay: '{node.name}'.")
            leaf_ids[node.name] = nid
        if parent_id is not None:
            adj[parent_id].append(nid)
            adj[nid].append(parent_id)
        for child in node.children:
            add_node(child, nid)
        return nid

    add_node(tree, None)

    expected_set = set(expected_labels)
    actual_set = set(leaf_ids.keys())
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        raise ValueError(
            f"Tap la cua cay khong khop DistanceMatrix (thieu={missing}, thua={extra})."
        )

    # Triet tieu cac nut trong bac 2 (vi du nut goc cua cay da dinh goc tu NJ / M6)
    leaf_id_set = set(leaf_ids.values())
    changed = True
    while changed:
        changed = False
        for nid in list(adj):
            if nid in leaf_id_set:
                continue
            nbrs = adj.get(nid)
            if nbrs is not None and len(nbrs) == 2:
                u, v = nbrs
                adj[u] = [v if x == nid else x for x in adj[u]]
                adj[v] = [u if x == nid else x for x in adj[v]]
                del adj[nid]
                del orig_names[nid]
                changed = True
                break

    # Chon nut tam (uu tien nut goc 0 neu con ton tai va la nut trong)
    if 0 in adj and 0 not in leaf_id_set:
        center_id = 0
    else:
        internal_ids = [nid for nid in adj if nid not in leaf_id_set]
        center_id = internal_ids[0] if internal_ids else next(iter(adj))

    label_to_idx = {lb: i for i, lb in enumerate(expected_labels)}
    n = len(expected_labels)

    edge_pairs: list[tuple[int, int]] = []
    side_cols: list[np.ndarray] = []
    node_labels: dict[int, str] = {}
    internal_counter = 0

    def assign_label(nid: int) -> None:
        nonlocal internal_counter
        if nid in node_labels:
            return
        name = orig_names[nid]
        if nid in leaf_id_set:
            node_labels[nid] = name or ""
        elif name:
            node_labels[nid] = name
        else:
            node_labels[nid] = f"I{internal_counter}"
            internal_counter += 1

    def dfs(u: int, parent: int | None) -> np.ndarray:
        assign_label(u)
        mask = np.zeros(n, dtype=bool)
        if u in leaf_id_set:
            mask[label_to_idx[orig_names[u]]] = True  # type: ignore[index]
        for v in adj[u]:
            if v == parent:
                continue
            child_mask = dfs(v, u)
            edge_pairs.append((u, v))
            side_cols.append(child_mask)
            mask |= child_mask
        return mask

    dfs(center_id, None)
    side = np.column_stack(side_cols) if side_cols else np.zeros((n, 0), dtype=bool)
    return adj, orig_names, leaf_id_set, center_id, edge_pairs, side, node_labels


def _build_fitted_tree(
    adj: dict[int, list[int]],
    orig_names: dict[int, str | None],
    center_id: int,
    edge_length_map: dict[tuple[int, int], float],
) -> TreeNode:
    """Tai tao TreeNode voi do dai nhanh da khop."""

    def build(u: int, parent: int | None, branch_len: float | None) -> TreeNode:
        children = [
            build(v, u, edge_length_map[(u, v)])
            for v in adj[u]
            if v != parent
        ]
        return TreeNode(name=orig_names[u], branch_length=branch_len, children=children)

    return build(center_id, None, None)


def _fit_tree_wls_prepared(
    tree: TreeNode,
    labels: list[str],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    d_obs: np.ndarray,
    d_tilde: np.ndarray,
    inv_d: np.ndarray,
    b_weighted: np.ndarray,
    *,
    non_negative: bool,
) -> TreeResult:
    """Loi tinh WLS/NNLS cho mot cay khi du lieu khoang cach da duoc chuan bi."""
    t0 = time.perf_counter()

    adj, orig_names, _, center_id, edge_pairs, side, node_labels = (
        _tree_to_undirected_structure(tree, labels)
    )

    # Ma tran thiet ke X in {0, 1}^{C(n, 2) x m}: canh e nam tren duong di (i, j)
    # khi va chi khi i va j nam o hai phia doi lap cua canh e.
    X = (side[pair_i] ^ side[pair_j]).astype(np.float64)

    # WLS voi w_ij = 1 / d_tilde_ij^2 <=> min_d || sqrt(W) X d - sqrt(W) D ||_2^2
    A = X * inv_d[:, np.newaxis]
    if non_negative:
        try:
            branch_lengths, _ = nnls(A, b_weighted, maxiter=max(1000, 50 * A.shape[1]))
        except RuntimeError:
            branch_lengths = lsq_linear(A, b_weighted, bounds=(0.0, np.inf)).x
    else:
        branch_lengths, *_ = np.linalg.lstsq(A, b_weighted, rcond=None)

    d_hat = X @ branch_lengths
    residuals = (d_obs - d_hat) / d_tilde
    e_fm = float(np.dot(residuals, residuals))

    n = len(labels)
    n_pairs = n * (n - 1) // 2
    df_reg = n_pairs - len(edge_pairs)
    df_phylip = n_pairs - 1

    percent_sd = 100.0 * math.sqrt(e_fm / df_reg) if df_reg > 0 else None
    percent_sd_phylip = 100.0 * math.sqrt(e_fm / df_phylip) if df_phylip > 0 else None
    n_negative = int(np.sum(branch_lengths < _NEG_TOL))

    edge_length_map: dict[tuple[int, int], float] = {}
    edges_out: list[tuple[str, str, float]] = []
    for (u, v), length in zip(edge_pairs, branch_lengths):
        val = float(length)
        edge_length_map[(u, v)] = val
        edge_length_map[(v, u)] = val
        edges_out.append((node_labels[u], node_labels[v], val))

    fitted_root = _build_fitted_tree(adj, orig_names, center_id, edge_length_map)
    newick = to_newick(fitted_root)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return TreeResult(
        method="fm_nnls" if non_negative else "fm",
        newick=newick,
        edges=edges_out,
        e_fm=e_fm,
        percent_sd=percent_sd,
        percent_sd_phylip=percent_sd_phylip,
        n_negative_branches=n_negative,
        runtime_ms=runtime_ms,
    )


def fit_tree_wls(
    tree: TreeNode,
    dm: DistanceMatrix,
    *,
    non_negative: bool = False,
    eps: float = 1e-6,
) -> TreeResult:
    """Khop do dai nhanh cua mot cay theo WLS hoac NNLS (d >= 0) cua Fitch-Margoliash.

    - Trong so: w_ij = 1 / max(D_ij, eps)^2.
    - non_negative=False: giai he binh phuong toi thieu co trong so (X^T W X) d = X^T W D.
    - non_negative=True: giai NNLS co trong so (scipy.optimize.nnls tren sqrt(W)X, sqrt(W)D).
    """
    pair_i, pair_j, d_obs, d_tilde, inv_d, b_weighted = _prepare_distance_data(dm, eps)
    return _fit_tree_wls_prepared(
        tree,
        dm.labels,
        pair_i,
        pair_j,
        d_obs,
        d_tilde,
        inv_d,
        b_weighted,
        non_negative=non_negative,
    )


# ---------------------------------------------------------------------------
# 3. Exhaustive Fitch-Margoliash search
# ---------------------------------------------------------------------------


def run_fm(
    dm: DistanceMatrix,
    *,
    non_negative: bool = False,
    top_k: int = 10,
    eps: float = 1e-6,
) -> tuple[TreeResult, list[TreeResult]]:
    """Chay Fitch-Margoliash vet can toan bo (2n - 5)!! cay va tra ve (best, top_k)."""
    if top_k < 1:
        raise ValueError(f"top_k phai >= 1, nhan duoc {top_k}.")

    t0 = time.perf_counter()
    pair_i, pair_j, d_obs, d_tilde, inv_d, b_weighted = _prepare_distance_data(dm, eps)
    candidates = generate_unrooted_trees(dm.labels)

    results: list[TreeResult] = [
        _fit_tree_wls_prepared(
            tree,
            dm.labels,
            pair_i,
            pair_j,
            d_obs,
            d_tilde,
            inv_d,
            b_weighted,
            non_negative=non_negative,
        )
        for tree in candidates
    ]

    results.sort(key=lambda r: (r.e_fm if r.e_fm is not None else math.inf, r.newick))
    total_runtime_ms = (time.perf_counter() - t0) * 1000.0

    best = results[0]
    best.runtime_ms = total_runtime_ms
    log_entry: dict[str, Any] = {
        "gene": dm.gene,
        "model": dm.model,
        "gap_mode": dm.gap_mode,
        "n_taxa": dm.n_taxa,
        "n_trees_evaluated": len(results),
        "non_negative": non_negative,
        "eps": eps,
        "total_runtime_ms": total_runtime_ms,
    }
    best.logs.append(log_entry)

    top_results = results[:top_k]
    return best, top_results
