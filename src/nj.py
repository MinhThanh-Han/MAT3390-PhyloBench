"""Module M4: Neighbor-Joining (Saitou & Nei, 1987) cai dat tu dau, do phuc tap O(n^3).

Ham chuan de ghep voi M6, M8, M9:

    run_nj(dm: DistanceMatrix) -> TreeResult

Cac buoc (PIPELINE.md, muc M4), lap khi con n > 3 nut hien hanh:
    1. r_i = sum_k D(i, k)
    2. Q(i, j) = (n - 2) D(i, j) - r_i - r_j
    3. Chon cap (i, j) co Q nho nhat; pha hoa theo chi so nho nhat
       (duyet i < j theo thu tu danh sach nut hien hanh, chi thay khi Q nho hon han).
    4. d(i, u) = D(i, j) / 2 + (r_i - r_j) / (2 (n - 2)),  d(j, u) = D(i, j) - d(i, u)
    5. D(u, k) = (D(i, k) + D(j, k) - D(i, j)) / 2
       Nut moi u duoc them vao CUOI danh sach nut hien hanh.
    6. Con 3 nut (a, b, c): noi vao nut tam v voi
       d(a, v) = (D(a, b) + D(a, c) - D(b, c)) / 2 (tuong tu cho b, c).

Cay ket qua la cay KHONG GOC, xuat Newick dang tam phan o goc (a:.., b:.., c:..)
qua `src/newick.py` (M7). Nhanh am duoc GIU NGUYEN (khong cat ve 0) va dem vao
`n_negative_branches`.
"""

from __future__ import annotations

import math
import time
from typing import Any

from .interfaces import DistanceMatrix, TreeResult
from .metrics import evaluate_wls_fit
from .newick import TreeNode, to_newick

NEG_TOL = -1e-12  # nguong coi mot nhanh la am (tranh sai so lam tron ~ -1e-17)
SYM_TOL = 1e-9  # sai so cho phep khi kiem tra doi xung / duong cheo
TIE_TOL = 1e-12  # Q chi duoc coi la nho hon khi nho hon han nguong nay

# ktra input

def validate_distance_matrix(dm: DistanceMatrix) -> None:
    """Kiem tra ma tran khoang cach hop le cho NJ; bao ValueError neu sai."""
    labels = list(dm.labels)
    n = len(labels)
    if n < 3:
        raise ValueError(f"NJ can it nhat 3 loai (nhan duoc {n}).")
    if len(set(labels)) != n:
        raise ValueError("Ten loai bi trung lap trong DistanceMatrix.")
    if any(not isinstance(lb, str) or not lb for lb in labels):
        raise ValueError("Ten loai phai la chuoi khac rong.")
    m = dm.matrix
    if len(m) != n or any(len(row) != n for row in m):
        raise ValueError(f"Ma tran phai co kich thuoc {n}x{n}.")
    for i in range(n):
        for j in range(n):
            v = m[i][j]
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"D({labels[i]}, {labels[j]}) khong phai so huu han: {v!r}.")
            if v < 0:
                raise ValueError(f"D({labels[i]}, {labels[j]}) = {v} < 0.")
        if abs(m[i][i]) > SYM_TOL:
            raise ValueError(f"Duong cheo D({labels[i]}, {labels[i]}) phai bang 0.")
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > SYM_TOL:
                raise ValueError(f"Ma tran khong doi xung tai ({labels[i]}, {labels[j]}).")


# Cac cong thuc NJ (tach rieng de kiem thu)


def compute_r(D: list[list[float]]) -> list[float]:
    """Buoc 1: r_i = sum_k D(i, k)."""
    return [sum(row) for row in D]


def compute_q(D: list[list[float]], r: list[float]) -> list[list[float]]:
    """Buoc 2: Q(i, j) = (n - 2) D(i, j) - r_i - r_j (duong cheo dat 0)."""
    n = len(D)
    return [
        [0.0 if i == j else (n - 2) * D[i][j] - r[i] - r[j] for j in range(n)]
        for i in range(n)
    ]


def select_pair(Q: list[list[float]]) -> tuple[int, int]:
    """Buoc 3: cap (i, j), i < j, co Q nho nhat; hoa thi giu cap co chi so nho nhat."""
    n = len(Q)
    best: tuple[int, int] | None = None
    best_q = math.inf
    for i in range(n):
        for j in range(i + 1, n):
            if Q[i][j] < best_q - TIE_TOL:
                best_q = Q[i][j]
                best = (i, j)
    assert best is not None
    return best


def branch_lengths_to_new_node(D: list[list[float]], r: list[float], i: int, j: int) -> tuple[float, float]:
    """Buoc 4: d(i, u) = D(i,j)/2 + (r_i - r_j) / (2(n-2)); d(j, u) = D(i,j) - d(i,u)."""
    n = len(D)
    d_iu = D[i][j] / 2.0 + (r[i] - r[j]) / (2.0 * (n - 2))
    return d_iu, D[i][j] - d_iu


def three_point_lengths(d_ab: float, d_ac: float, d_bc: float) -> tuple[float, float, float]:
    """Buoc 6: do dai 3 nhanh noi a, b, c vao nut tam v."""
    return (
        (d_ab + d_ac - d_bc) / 2.0,
        (d_ab + d_bc - d_ac) / 2.0,
        (d_ac + d_bc - d_ab) / 2.0,
    )

# Thuat toan chinh

def _round_matrix(m: list[list[float]], digits: int = 10) -> list[list[float]]:
    return [[round(x, digits) for x in row] for row in m]


def neighbor_joining(
    labels: list[str], matrix: list[list[float]]
) -> tuple[TreeNode, list[tuple[str, str, float]], list[dict[str, Any]]]:
    """Chay NJ tren (labels, matrix); tra ve (cay TreeNode khong goc, edges, logs).

    `edges` gom cac bo (nut cha, nut con, do dai) voi nut trong dat ten U1, U2, ...
    theo thu tu tao ra va nut tam cuoi cung ten V.
    """
    names = list(labels)
    D = [[float(x) for x in row] for row in matrix]
    nodes: dict[str, TreeNode] = {name: TreeNode(name=name) for name in names}
    edges: list[tuple[str, str, float]] = []
    logs: list[dict[str, Any]] = []
    step = 0

    while len(names) > 3:
        step += 1
        n = len(names)
        r = compute_r(D)
        Q = compute_q(D, r)
        i, j = select_pair(Q)
        d_iu, d_ju = branch_lengths_to_new_node(D, r, i, j)
        u = f"U{step}"

        # Nut moi u: con la names[i], names[j] (ten nut trong khong xuat ra Newick)
        ci, cj = nodes.pop(names[i]), nodes.pop(names[j])
        ci.branch_length, cj.branch_length = d_iu, d_ju
        nodes[u] = TreeNode(name=None, children=[ci, cj])
        edges.append((u, names[i], d_iu))
        edges.append((u, names[j], d_ju))

        # Buoc 5: khoang cach tu u den cac nut con lai
        keep = [k for k in range(n) if k not in (i, j)]
        d_u = [(D[i][k] + D[j][k] - D[i][j]) / 2.0 for k in keep]

        logs.append({
            "step": step,
            "n_nodes": n,
            "nodes": list(names),
            "r": {names[k]: r[k] for k in range(n)},
            "Q": _round_matrix(Q),
            "pair": (names[i], names[j]),
            "q_min": Q[i][j],
            "new_node": u,
            "branch_lengths": {names[i]: d_iu, names[j]: d_ju},
            "dist_to_new_node": {names[k]: d for k, d in zip(keep, d_u)},
        })

        new_D = [[D[a][b] for b in keep] for a in keep]
        for row, d in zip(new_D, d_u):
            row.append(d)
        new_D.append(d_u + [0.0])
        D = new_D
        names = [names[k] for k in keep] + [u]

    # Buoc 6: ba nut cuoi noi vao nut tam V
    a, b, c = names
    d_av, d_bv, d_cv = three_point_lengths(D[0][1], D[0][2], D[1][2])
    final_children = []
    for name, length in ((a, d_av), (b, d_bv), (c, d_cv)):
        child = nodes.pop(name)
        child.branch_length = length
        final_children.append(child)
        edges.append(("V", name, length))
    logs.append({
        "step": step + 1,
        "n_nodes": 3,
        "nodes": [a, b, c],
        "final": True,
        "new_node": "V",
        "branch_lengths": {a: d_av, b: d_bv, c: d_cv},
    })

    return TreeNode(name=None, children=final_children), edges, logs


def run_nj(dm: DistanceMatrix) -> TreeResult:
    """Ham chuan M4: dung cay NJ tu `DistanceMatrix` va tra ve `TreeResult`.

    - `method = "nj"`; `newick` co do dai nhanh (cay khong goc, tam phan o goc).
    - `edges`: (nut cha, nut con, do dai); `logs`: r_i, Q, cap chon, nhanh moi tung vong.
    - `n_negative_branches`: so nhanh < 0 (giu nguyen gia tri am, khong cat ve 0).
    - `runtime_ms`: chi tinh thoi gian chay thuat toan NJ.
    - Bo sung `e_fm`, `percent_sd`, `percent_sd_phylip` (WLS, tu `src/metrics.py`).
    """
    validate_distance_matrix(dm)

    t0 = time.perf_counter()
    tree, edges, logs = neighbor_joining(list(dm.labels), dm.matrix)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    newick = to_newick(tree)
    n_neg = sum(1 for _, _, length in edges if length < NEG_TOL)
    fit = evaluate_wls_fit(newick, dm)

    return TreeResult(
        method="nj",
        newick=newick,
        edges=edges,
        e_fm=fit["e_fm"],
        percent_sd=fit["percent_sd"],
        percent_sd_phylip=fit["percent_sd_phylip"],
        n_negative_branches=n_neg,
        runtime_ms=runtime_ms,
        logs=logs,
    )


def format_logs(result: TreeResult, digits: int = 4) -> str:
    """Trinh bay nhat ky NJ thanh van ban de doc (dung trong notebook)."""
    lines: list[str] = []
    for log in result.logs:
        if log.get("final"):
            bl = ", ".join(f"d({k},V)={v:.{digits}f}" for k, v in log["branch_lengths"].items())
            lines.append(f"Buoc cuoi: noi {', '.join(log['nodes'])} vao V: {bl}")
            continue
        nodes = log["nodes"]
        lines.append(f"Vong {log['step']} (n = {log['n_nodes']}): nut hien hanh {nodes}")
        lines.append("  r: " + ", ".join(f"{k}={v:.{digits}f}" for k, v in log["r"].items()))
        width = max(8, max(len(x) for x in nodes) + 1)
        lines.append("  Q: " + "".join(f"{x:>{width + digits}}" for x in nodes))
        for name, row in zip(nodes, log["Q"]):
            lines.append(f"     {name:<{width}}" + "".join(f"{v:>{width + digits}.{digits}f}" for v in row))
        a, b = log["pair"]
        bl = log["branch_lengths"]
        lines.append(
            f"  Chon ({a}, {b}) voi Q = {log['q_min']:.{digits}f} -> {log['new_node']}: "
            f"d({a},{log['new_node']})={bl[a]:.{digits}f}, d({b},{log['new_node']})={bl[b]:.{digits}f}"
        )
    return "\n".join(lines)
