from __future__ import annotations

import math
from typing import Any

from .interfaces import DistanceMatrix, TreeResult
from .newick import TreeNode, extract_bipartitions, pairwise_distances, parse_newick

REF_TREE_6 = "(((((Homo_sap,Pan_tro),Gor_gor),Pon_abe),Mac_mul),Bos_tau);"

def _as_tree(tree: TreeNode | TreeResult | str) -> TreeNode:
    if isinstance(tree, TreeNode):
        return tree
    if isinstance(tree, TreeResult):
        return parse_newick(tree.newick)
    if isinstance(tree, str):
        return parse_newick(tree)
    raise TypeError(f"Khong ho tro kieu cay: {type(tree).__name__}")


## Hàm 1 – robinson_foulds(tree_a, tree_b) (Đo độ lệch cấu trúc cây)
def robinson_foulds(
    tree_a: TreeNode | TreeResult | str,
    tree_b: TreeNode | TreeResult | str,
) -> dict[str, Any]:
    ta, tb = _as_tree(tree_a), _as_tree(tree_b)
    leaves_a, leaves_b = set(ta.leaves()), set(tb.leaves())
    if leaves_a != leaves_b:
        raise ValueError(f"Hai cay khong cung tap la: {leaves_a ^ leaves_b}")

    n = len(leaves_a)
    bip_a = extract_bipartitions(ta, include_trivial=False)
    bip_b = extract_bipartitions(tb, include_trivial=False)

    rf = len(bip_a ^ bip_b)              # Hieu doi xung: so phan hoach chi co o 1 trong 2 cay
    max_rf = max(0, 2 * (n - 3))         # Voi n=6, moi cay co toi da 3 nhanh trong -> max_rf = 6
    rf_norm = (rf / max_rf) if max_rf > 0 else 0.0

    return {
        "rf": rf,
        "max_rf": max_rf,
        "rf_norm": rf_norm,
        "same_topology": rf == 0,
    }


# Hàm 2 – evaluate_wls_fit(tree, dm, eps=1e-6) (Đo độ lệch khoảng cách cây)
def evaluate_wls_fit(
    tree: TreeNode | TreeResult | str,
    dm: DistanceMatrix,
    *,
    eps: float = 1e-6,
) -> dict[str, float | None]:
    t = _as_tree(tree)
    d_tree = pairwise_distances(t)
    labels = dm.labels
    n = dm.n_taxa

    e_fm = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            u, v = labels[i], labels[j]
            d_obs = dm.matrix[i][j]
            d_hat = d_tree.get((u, v), d_tree.get((v, u)))
            if d_hat is None:
                raise ValueError(f"Thieu cap ({u}, {v}) trong cay.")
            denom = max(d_obs, eps)      # Chan duoi tranh chia cho 0 (vd HBB complete)
            e_fm += ((d_obs - d_hat) / denom) ** 2

    n_pairs = n * (n - 1) // 2           # C(n, 2)
    df_reg = n_pairs - (2 * n - 3)       # Bac tu do hoi quy (n >= 4 -> df >= 1)
    df_phylip = n_pairs - 1              # Mau so cua PHYLIP fitch: (n(n-1) - 2) / 2

    percent_sd = 100.0 * math.sqrt(e_fm / df_reg) if df_reg > 0 else None
    percent_sd_phylip = 100.0 * math.sqrt(e_fm / df_phylip) if df_phylip > 0 else None

    return {
        "e_fm": e_fm,
        "percent_sd": percent_sd,
        "percent_sd_phylip": percent_sd_phylip,
    }

# Hàm 3 – count_negative_branches(tree) (Đếm số nhánh âm)
def count_negative_branches(
    tree: TreeNode | TreeResult | str,
    *,
    tol: float = -1e-12,
) -> int:
    root = _as_tree(tree)
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.branch_length is not None and node.branch_length < tol:
            count += 1
        stack.extend(node.children)
    return count

#
#Hàm 4 – compare_trees(tree_a, tree_b) (So sánh tổng hợp 2 cây)
def compare_trees(
    tree_a: TreeNode | TreeResult | str,
    tree_b: TreeNode | TreeResult | str,
) -> dict[str, Any]:
    ta, tb = _as_tree(tree_a), _as_tree(tree_b)
    rf_info = robinson_foulds(ta, tb)

    da = pairwise_distances(ta)
    db = pairwise_distances(tb)
    max_dist_diff = max(
        abs(da[pair] - db.get(pair, db.get((pair[1], pair[0]), 0.0)))
        for pair in da
    )

    return {
        **rf_info,
        "max_pairwise_dist_diff": max_dist_diff,
    }