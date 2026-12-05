"""Module M7: Doc/xuat Newick, dinh goc theo outgroup, trich xuat bipartitions va ve cay.

Cung cap:
- `TreeNode`: cau truc cay phat sinh chung loai (ho tro ca co goc va khong goc).
- `parse_newick` / `to_newick`: doc va xuat chuoi Newick co do dai nhanh.
- `root_tree_by_outgroup`: dinh goc cay theo loai ngoai nhom (mac dinh `Bos_tau`).
- `extract_bipartitions`: trich xuat tap phan hoach khong tam thuong (phuc vu Robinson-Foulds).
- `pairwise_distances`: tinh khoang cach doc cay giua moi cap la.
- `plot_rooted_tree` / `plot_unrooted_tree`: ve cay bang Matplotlib.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Bipartition = frozenset[frozenset[str]]

_NEWICK_META = frozenset("(),:; \t\r\n'\"")


@dataclass
class TreeNode:
    """Nut trong cay phat sinh chung loai."""

    name: str | None = None
    branch_length: float | None = None
    children: list[TreeNode] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        """Tra ve True neu nut la nut la (khong co nut con)."""
        return len(self.children) == 0

    def leaves(self) -> list[str]:
        """Tra ve danh sach ten cac nut la theo thu tu duyet truoc."""
        if self.is_leaf:
            return [self.name] if self.name is not None else []
        result: list[str] = []
        for child in self.children:
            result.extend(child.leaves())
        return result

    def copy(self) -> TreeNode:
        """Tao ban sao doc lap toan bo cay con."""
        return TreeNode(
            name=self.name,
            branch_length=self.branch_length,
            children=[child.copy() for child in self.children],
        )


# ---------------------------------------------------------------------------
# Newick parser & serializer
# ---------------------------------------------------------------------------


def _tokenize_newick(text: str) -> list[str]:
    """Tach chuoi Newick thanh danh sach token, ho tro nhan dat trong dau nhay."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    single_char_tokens = {"(", ")", ",", ":", ";"}

    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in single_char_tokens:
            tokens.append(ch)
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if text[i] == quote:
                    if i + 1 < n and text[i + 1] == quote:
                        buf.append(quote)
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                buf.append(text[i])
                i += 1
            if not closed:
                raise ValueError("Chuoi Newick co dau nhay chua dong.")
            tokens.append("".join(buf))
            continue

        start = i
        while i < n and not text[i].isspace() and text[i] not in single_char_tokens:
            i += 1
        tokens.append(text[start:i])

    return tokens


def parse_newick(text: str) -> TreeNode:
    """Doc chuoi Newick (co hoac khong co do dai nhanh) thanh cay `TreeNode`."""
    tokens = _tokenize_newick(text)
    if not tokens:
        raise ValueError("Chuoi Newick rong.")

    pos = 0
    struct_stops = {",", ")", ":", ";"}

    def parse_length() -> float | None:
        nonlocal pos
        if pos >= len(tokens) or tokens[pos] != ":":
            return None
        pos += 1
        if pos >= len(tokens) or tokens[pos] in struct_stops or tokens[pos] == "(":
            raise ValueError("Thieu gia tri do dai nhanh sau dau ':'.")
        raw = tokens[pos]
        pos += 1
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"Do dai nhanh khong hop le: '{raw}'.") from exc
        if not math.isfinite(value):
            raise ValueError(f"Do dai nhanh phai la so huu han: '{raw}'.")
        return value

    def parse_subtree() -> TreeNode:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Chuoi Newick ket thuc bat ngo.")

        if tokens[pos] == "(":
            pos += 1
            children: list[TreeNode] = []
            if pos < len(tokens) and tokens[pos] == ")":
                raise ValueError("Nhom '()' rong khong hop le trong Newick.")
            while True:
                children.append(parse_subtree())
                if pos >= len(tokens):
                    raise ValueError("Thieu dau ')' dong nhom Newick.")
                if tokens[pos] == ",":
                    pos += 1
                    continue
                if tokens[pos] == ")":
                    pos += 1
                    break
                raise ValueError(f"Ky tu khong mong doi '{tokens[pos]}' trong nhom Newick.")

            name: str | None = None
            if pos < len(tokens) and tokens[pos] not in struct_stops and tokens[pos] != "(":
                name = tokens[pos]
                pos += 1
            length = parse_length()
            return TreeNode(name=name, branch_length=length, children=children)

        if tokens[pos] in struct_stops:
            raise ValueError(f"Thieu ten nut la truoc '{tokens[pos]}'.")
        name = tokens[pos]
        pos += 1
        length = parse_length()
        return TreeNode(name=name, branch_length=length)

    root = parse_subtree()
    if pos < len(tokens) and tokens[pos] == ";":
        pos += 1
    if pos != len(tokens):
        raise ValueError(f"Du lieu thua o cuoi chuoi Newick tai token '{tokens[pos]}'.")
    return root


def _format_label(name: str) -> str:
    if name == "" or any(ch in _NEWICK_META for ch in name):
        escaped = name.replace("'", "''")
        return f"'{escaped}'"
    return name


def _format_length(value: float, precision: int = 10) -> str:
    if abs(value) == 0.0:
        return "0"
    return f"{value:.{precision}g}"


def to_newick(
    root: TreeNode,
    *,
    include_semicolon: bool = True,
    float_precision: int = 10,
) -> str:
    """Xuat cay `TreeNode` thanh chuoi Newick (giu do dai nhanh neu co)."""

    def serialize(node: TreeNode) -> str:
        parts: list[str] = []
        if not node.is_leaf:
            inner = ",".join(serialize(child) for child in node.children)
            parts.append(f"({inner})")
        if node.name is not None:
            parts.append(_format_label(node.name))
        if node.branch_length is not None:
            parts.append(f":{_format_length(node.branch_length, float_precision)}")
        return "".join(parts)

    body = serialize(root)
    return f"{body};" if include_semicolon else body


# ---------------------------------------------------------------------------
# Undirected tree conversion (suppresses degree-2 nodes such as existing root)
# ---------------------------------------------------------------------------


def _merge_lengths(a: float | None, b: float | None) -> float | None:
    if a is None and b is None:
        return None
    return (a or 0.0) + (b or 0.0)


def _to_undirected_graph(
    root: TreeNode,
) -> tuple[dict[int, dict[int, float | None]], dict[int, str | None], dict[str, int]]:
    """Chuyen cay thanh do thi vo huong, triet tieu nut bac 2 (ke ca goc cu)."""
    adj: dict[int, dict[int, float | None]] = {}
    labels: dict[int, str | None] = {}
    leaf_ids: dict[str, int] = {}
    next_id = 0

    def add_node(node: TreeNode, parent_id: int | None) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        adj[nid] = {}
        labels[nid] = node.name
        if node.is_leaf:
            if not node.name:
                raise ValueError("Nut la trong cay phai co ten khac rong.")
            if node.name in leaf_ids:
                raise ValueError(f"Ten loai bi trung lap trong cay: '{node.name}'.")
            leaf_ids[node.name] = nid
        if parent_id is not None:
            adj[parent_id][nid] = node.branch_length
            adj[nid][parent_id] = node.branch_length
        for child in node.children:
            add_node(child, nid)
        return nid

    add_node(root, None)

    # Triet tieu cac nut trung gian co bac 2 (vi du nut goc cua cay da dinh goc)
    leaf_id_set = set(leaf_ids.values())
    changed = True
    while changed:
        changed = False
        for nid in list(adj):
            if nid in leaf_id_set:
                continue
            neighbors = adj.get(nid)
            if neighbors is not None and len(neighbors) == 2:
                (u, len_u), (v, len_v) = list(neighbors.items())
                merged = _merge_lengths(len_u, len_v)
                del adj[u][nid]
                del adj[v][nid]
                adj[u][v] = merged
                adj[v][u] = merged
                del adj[nid]
                del labels[nid]
                changed = True
                break

    return adj, labels, leaf_ids


# ---------------------------------------------------------------------------
# Outgroup rooting, bipartitions, and pairwise distances
# ---------------------------------------------------------------------------


def root_tree_by_outgroup(
    root: TreeNode,
    outgroup: str = "Bos_tau",
    *,
    outgroup_split_ratio: float = 0.5,
) -> TreeNode:
    """Dinh goc cay theo outgroup (mac dinh `Bos_tau`), bao toan khoang cach cap."""
    if not (0.0 <= outgroup_split_ratio <= 1.0):
        raise ValueError("outgroup_split_ratio phai nam trong doan [0, 1].")

    adj, labels, leaf_ids = _to_undirected_graph(root)
    if outgroup not in leaf_ids:
        raise ValueError(f"Khong tim thay outgroup '{outgroup}' trong cay.")
    if len(leaf_ids) < 2:
        raise ValueError("Cay can it nhat 2 loai de dinh goc.")

    out_id = leaf_ids[outgroup]
    neighbors = adj[out_id]
    if len(neighbors) != 1:
        raise ValueError(f"Nut la outgroup '{outgroup}' khong hop le (bac != 1).")

    nbr_id, edge_len = next(iter(neighbors.items()))
    if edge_len is None:
        out_len: float | None = None
        in_len: float | None = None
    else:
        out_len = edge_len * outgroup_split_ratio
        in_len = edge_len * (1.0 - outgroup_split_ratio)

    def build_subtree(nid: int, parent_id: int, branch_len: float | None) -> TreeNode:
        children = [
            build_subtree(child_id, nid, child_len)
            for child_id, child_len in adj[nid].items()
            if child_id != parent_id
        ]
        return TreeNode(name=labels[nid], branch_length=branch_len, children=children)

    ingroup_root = build_subtree(nbr_id, out_id, in_len)
    outgroup_leaf = TreeNode(name=outgroup, branch_length=out_len)
    return TreeNode(children=[ingroup_root, outgroup_leaf])


def _canonical_split(side_a: frozenset[str], side_b: frozenset[str]) -> Bipartition:
    return frozenset((side_a, side_b))


def extract_bipartitions(
    root: TreeNode,
    *,
    include_trivial: bool = False,
) -> set[Bipartition]:
    """Trich xuat tap phan hoach (bipartition) cua cay khong goc phuc vu Robinson-Foulds.

    Mac dinh chi tra ve cac phan hoach khong tam thuong (moi phia >= 2 la).
    """
    adj, labels, leaf_ids = _to_undirected_graph(root)
    all_leaves = frozenset(leaf_ids.keys())
    leaf_id_set = set(leaf_ids.values())
    if len(all_leaves) < 2:
        return set()

    splits: set[Bipartition] = set()
    start_id = next(iter(adj))

    def dfs(nid: int, parent_id: int | None) -> frozenset[str]:
        if nid in leaf_id_set:
            sub_leaves = frozenset({labels[nid]})  # type: ignore[arg-type]
        else:
            sub_leaves = frozenset()

        for child_id in adj[nid]:
            if child_id == parent_id:
                continue
            child_leaves = dfs(child_id, nid)
            sub_leaves = sub_leaves | child_leaves
            other_leaves = all_leaves - child_leaves
            if include_trivial or (len(child_leaves) >= 2 and len(other_leaves) >= 2):
                splits.add(_canonical_split(child_leaves, other_leaves))

        return sub_leaves

    dfs(start_id, None)
    return splits


def pairwise_distances(root: TreeNode) -> dict[tuple[str, str], float]:
    """Tinh tong do dai nhanh giua moi cap nut la (i < j)."""
    adj, labels, leaf_ids = _to_undirected_graph(root)
    names = sorted(leaf_ids.keys())
    dists: dict[tuple[str, str], float] = {}

    for idx, src_name in enumerate(names):
        src_id = leaf_ids[src_name]
        dist_map: dict[int, float] = {src_id: 0.0}
        stack = [src_id]
        while stack:
            u = stack.pop()
            for v, edge_len in adj[u].items():
                if v not in dist_map:
                    dist_map[v] = dist_map[u] + (1.0 if edge_len is None else edge_len)
                    stack.append(v)

        for dst_name in names[idx + 1 :]:
            dists[(src_name, dst_name)] = dist_map[leaf_ids[dst_name]]

    return dists


# ---------------------------------------------------------------------------
# Matplotlib visualization (Rooted phylogram & Unrooted Equal-Angle layout)
# ---------------------------------------------------------------------------


def _has_branch_lengths(root: TreeNode) -> bool:
    if root.branch_length is not None:
        return True
    return any(_has_branch_lengths(child) for child in root.children)


def _prepare_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    fig, created_ax = plt.subplots(figsize=figsize)
    return fig, created_ax


def _save_if_requested(fig: Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")


def plot_rooted_tree(
    root: TreeNode,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    show_branch_lengths: bool = True,
    show_internal_labels: bool = True,
    outgroup: str | None = None,
    branch_color: str = "#1f2937",
    outgroup_color: str = "#dc2626",
    font_size: int = 10,
    figsize: tuple[float, float] = (8.5, 5.0),
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Ve cay co goc (phylogram/cladogram) bang Matplotlib."""
    fig, ax = _prepare_axes(ax, figsize)
    use_lengths = _has_branch_lengths(root)

    leaf_order = root.leaves()
    n_leaves = len(leaf_order)
    if n_leaves == 0:
        raise ValueError("Cay khong co nut la de ve.")

    coords: dict[int, tuple[float, float]] = {}
    leaf_counter = 0

    def assign_coords(node: TreeNode, depth: float) -> tuple[float, float]:
        nonlocal leaf_counter
        if node is root:
            step = 0.0
        elif node.branch_length is None:
            step = 1.0
        else:
            step = node.branch_length
        x = depth + step
        if node.is_leaf:
            y = float(n_leaves - 1 - leaf_counter)
            leaf_counter += 1
            coords[id(node)] = (x, y)
            return x, y

        child_ys = [assign_coords(child, x)[1] for child in node.children]
        y = 0.5 * (min(child_ys) + max(child_ys))
        coords[id(node)] = (x, y)
        return x, y

    assign_coords(root, 0.0)

    xs = [xy[0] for xy in coords.values()]
    min_x, max_x = min(xs), max(xs)
    span_x = max(max_x - min_x, 1.0)
    label_pad = span_x * 0.02

    def draw_node(node: TreeNode) -> None:
        px, py = coords[id(node)]
        if not node.is_leaf:
            child_ys = [coords[id(c)][1] for c in node.children]
            ax.plot([px, px], [min(child_ys), max(child_ys)], color=branch_color, lw=1.6)

            if show_internal_labels and node.name:
                ax.text(
                    px,
                    py + 0.12,
                    node.name,
                    fontsize=max(font_size - 2, 7),
                    color="#4b5563",
                    ha="right",
                    va="bottom",
                )

            for child in node.children:
                cx, cy = coords[id(child)]
                ax.plot([px, cx], [cy, cy], color=branch_color, lw=1.6)
                if show_branch_lengths and child.branch_length is not None:
                    mid_x = 0.5 * (px + cx)
                    ax.text(
                        mid_x,
                        cy + 0.08,
                        _format_length(child.branch_length, 4),
                        fontsize=max(font_size - 2, 7),
                        color="#6b7280",
                        ha="center",
                        va="bottom",
                    )
                draw_node(child)
        else:
            is_out = outgroup is not None and node.name == outgroup
            ax.scatter([px], [py], color=outgroup_color if is_out else branch_color, s=22, zorder=3)
            ax.text(
                px + label_pad,
                py,
                node.name or "",
                fontsize=font_size,
                fontweight="bold" if is_out else "normal",
                color=outgroup_color if is_out else "#111827",
                ha="left",
                va="center",
            )

    draw_node(root)

    max_label_len = max(len(name) for name in leaf_order)
    right_pad = span_x * (0.14 + 0.015 * max_label_len)

    ax.set_xlim(min_x - span_x * 0.06, max_x + right_pad)
    ax.set_ylim(-0.6, n_leaves - 0.4)
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    if use_lengths:
        ax.set_xlabel("Khoang cach tien hoa (substitutions / site)", fontsize=font_size)
    else:
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])

    if title:
        ax.set_title(title, fontsize=font_size + 2, fontweight="bold", pad=10)

    _save_if_requested(fig, save_path)
    return fig, ax


def plot_unrooted_tree(
    root: TreeNode,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    show_branch_lengths: bool = True,
    outgroup: str | None = None,
    branch_color: str = "#1f2937",
    outgroup_color: str = "#dc2626",
    font_size: int = 10,
    figsize: tuple[float, float] = (7.0, 7.0),
    save_path: str | Path | None = None,
) -> tuple[Figure, Axes]:
    """Ve cay khong goc bang thuat toan Equal-Angle tren Matplotlib."""
    fig, ax = _prepare_axes(ax, figsize)
    adj, labels, leaf_ids = _to_undirected_graph(root)
    n_leaves = len(leaf_ids)
    if n_leaves == 0:
        raise ValueError("Cay khong co nut la de ve.")

    leaf_id_set = set(leaf_ids.values())
    use_lengths = any(
        edge_len is not None
        for nbrs in adj.values()
        for edge_len in nbrs.values()
    )

    # Chon mot nut trong lam tam (uu tien nut bac cao nhat)
    internal_nodes = [nid for nid in adj if nid not in leaf_id_set]
    center_id = (
        max(internal_nodes, key=lambda nid: len(adj[nid]))
        if internal_nodes
        else next(iter(adj))
    )

    # Dem so la cua moi nhanh con theo huong tu center_id
    subtree_leaf_count: dict[tuple[int, int], int] = {}

    def count_leaves(u: int, parent: int) -> int:
        if u in leaf_id_set:
            cnt = 1
        else:
            cnt = sum(count_leaves(v, u) for v in adj[u] if v != parent)
        subtree_leaf_count[(parent, u)] = cnt
        return cnt

    for nbr in adj[center_id]:
        count_leaves(nbr, center_id)

    positions: dict[int, tuple[float, float]] = {center_id: (0.0, 0.0)}
    leaf_angles: dict[int, float] = {}
    drawn_edges: list[tuple[int, int, float | None, float]] = []

    def layout_equal_angle(
        u: int, parent: int | None, angle_start: float, angle_span: float
    ) -> None:
        ux, uy = positions[u]
        children = [v for v in adj[u] if v != parent]
        if not children:
            return

        total_sub_leaves = sum(subtree_leaf_count[(u, v)] for v in children)
        cursor = angle_start
        for v in children:
            frac = subtree_leaf_count[(u, v)] / max(total_sub_leaves, 1)
            wedge = angle_span * frac
            mid_angle = cursor + 0.5 * wedge

            raw_len = adj[u][v]
            draw_len = 1.0 if raw_len is None else max(abs(raw_len), 0.02)
            vx = ux + draw_len * math.cos(mid_angle)
            vy = uy + draw_len * math.sin(mid_angle)
            positions[v] = (vx, vy)
            drawn_edges.append((u, v, raw_len, mid_angle))
            if v in leaf_id_set:
                leaf_angles[v] = mid_angle

            layout_equal_angle(v, u, cursor, wedge)
            cursor += wedge

    layout_equal_angle(center_id, None, 0.0, 2.0 * math.pi)

    xs_all = [p[0] for p in positions.values()]
    ys_all = [p[1] for p in positions.values()]
    span = max(max(xs_all) - min(xs_all), max(ys_all) - min(ys_all), 1.0)
    length_offset = 0.022 * span
    label_offset = 0.04 * span

    for u, v, raw_len, angle in drawn_edges:
        ux, uy = positions[u]
        vx, vy = positions[v]
        ax.plot([ux, vx], [uy, vy], color=branch_color, lw=1.6, zorder=1)
        if show_branch_lengths and raw_len is not None:
            mx, my = 0.5 * (ux + vx), 0.5 * (uy + vy)
            nx, ny = -math.sin(angle), math.cos(angle)
            ax.text(
                mx + length_offset * nx,
                my + length_offset * ny,
                _format_length(raw_len, 4),
                fontsize=max(font_size - 2, 7),
                color="#6b7280",
                ha="center",
                va="center",
            )

    for lid in leaf_id_set:
        lx, ly = positions[lid]
        angle = leaf_angles.get(lid, 0.0)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        name = labels[lid] or ""
        is_out = outgroup is not None and name == outgroup
        ax.scatter([lx], [ly], color=outgroup_color if is_out else branch_color, s=24, zorder=3)
        ax.text(
            lx + label_offset * cos_a,
            ly + label_offset * sin_a,
            name,
            fontsize=font_size,
            fontweight="bold" if is_out else "normal",
            color=outgroup_color if is_out else "#111827",
            ha="left" if cos_a >= 0 else "right",
            va="bottom" if sin_a >= 0.25 else ("top" if sin_a <= -0.25 else "center"),
        )

    pad = 0.24 * span
    ax.set_xlim(min(xs_all) - pad, max(xs_all) + pad)
    ax.set_ylim(min(ys_all) - pad, max(ys_all) + pad)
    ax.set_aspect("equal")
    ax.axis("off")

    if use_lengths:
        bar_len = round(span * 0.15, 3) or 0.1
        bx0 = min(xs_all) - pad * 0.65
        by0 = min(ys_all) - pad * 0.72
        ax.plot([bx0, bx0 + bar_len], [by0, by0], color="#374151", lw=2.0)
        ax.text(
            bx0 + 0.5 * bar_len,
            by0 + 0.025 * span,
            _format_length(bar_len, 4),
            fontsize=max(font_size - 2, 7),
            color="#374151",
            ha="center",
            va="bottom",
        )

    if title:
        ax.set_title(title, fontsize=font_size + 2, fontweight="bold", pad=10)

    _save_if_requested(fig, save_path)
    return fig, ax
