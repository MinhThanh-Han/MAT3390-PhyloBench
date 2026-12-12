"""Module M6: Thuat toan Hybrid NJ + FM (dung topology NJ, toi uu nhanh bang WLS/NNLS)."""

from __future__ import annotations

import time
from typing import Any

from .fm import fit_tree_wls, run_fm
from .interfaces import DistanceMatrix, TreeResult
from .metrics import REF_TREE_6, robinson_foulds
from .newick import parse_newick
from .nj import run_nj

# Ham loi 1: Chay Hybrid NJ + FM (topology NJ + toi uu do dai nhanh bang WLS/NNLS)
def run_hybrid(
    dm: DistanceMatrix,
    *,
    non_negative: bool = False,
    eps: float = 1e-6,
) -> TreeResult:
    """Chay Hybrid NJ + FM: lay topology cua NJ roi toi uu do dai nhanh bang WLS/NNLS."""
    t0 = time.perf_counter()

    nj_res = run_nj(dm) # Lấy khung cây M4
    nj_tree = parse_newick(nj_res.newick) # Chuyển đổi cây Newick sang cấu trúc dữ liệu cây

    fitted = fit_tree_wls(nj_tree, dm, non_negative=non_negative, eps=eps) # Tối ưu cây bằng WLS/NNLS
    total_runtime_ms = (time.perf_counter() - t0) * 1000

    # Tính mức giảm E_FM từ NJ -> Hybrid
    
    efm_before = nj_res.e_fm
    efm_after = fitted.e_fm
    efm_reduction: float | None = None
    efm_reduction_pct: float | None = None
    if efm_before is not None and efm_after is not None:
        efm_reduction = efm_before - efm_after
        efm_reduction_pct = (
            100.0 * efm_reduction / efm_before if efm_before > 1e-15 else 0.0
        )

    log_entry: dict[str, Any] = {
        "gene": dm.gene,
        "model": dm.model,
        "gap_mode": dm.gap_mode,
        "n_taxa": dm.n_taxa,
        "non_negative": non_negative,
        "eps": eps,
        "nj_e_fm": efm_before,
        "hybrid_e_fm": efm_after,
        "e_fm_reduction": efm_reduction,
        "e_fm_reduction_pct": efm_reduction_pct,
        "nj_percent_sd": nj_res.percent_sd,
        "hybrid_percent_sd": fitted.percent_sd,
        "nj_negative_branches": nj_res.n_negative_branches,
        "hybrid_negative_branches": fitted.n_negative_branches,
        "nj_runtime_ms": nj_res.runtime_ms,
        "wls_runtime_ms": fitted.runtime_ms,
        "total_runtime_ms": total_runtime_ms,
    }

    return TreeResult(
        method="hybrid_nnls" if non_negative else "hybrid",
        newick=fitted.newick,
        edges=fitted.edges,
        e_fm=fitted.e_fm,
        percent_sd=fitted.percent_sd,
        percent_sd_phylip=fitted.percent_sd_phylip,
        n_negative_branches=fitted.n_negative_branches,
        runtime_ms=total_runtime_ms,
        logs=[log_entry],
    )

# Ham loi 2: So sanh tong hop NJ (M4), Hybrid (M6) va FM vet can (M5)
def compare_nj_hybrid_fm(
    dm: DistanceMatrix,
    *,
    non_negative: bool = False,
    eps: float = 1e-6,
    max_fm_taxa: int = 7,
    reference_tree: str | None = REF_TREE_6,
) -> dict[str, Any]:
    """So sánh kết quả của NJ, Hybrid và FM (nếu có thể) với cây tham chiếu (nếu có)."""
    nj_res = run_nj(dm)
    hybrid_res = run_hybrid(dm, non_negative=non_negative, eps=eps)

    # Chi chay FM vet can khi n <= max_fm_taxa (mac dinh <= 7); n >= 8 bo qua an toan
    fm_res: TreeResult | None = None
    fm_top: list[TreeResult] = []
    if dm.n_taxa <= max_fm_taxa:
        fm_res, fm_top = run_fm(dm, non_negative=non_negative, top_k=10, eps=eps)

    # Tinh % giam sai so E_FM tu NJ -> Hybrid
    efm_reduction_pct: float | None = None
    if nj_res.e_fm is not None and hybrid_res.e_fm is not None:
        efm_reduction_pct = (
            100.0 * (nj_res.e_fm - hybrid_res.e_fm) / nj_res.e_fm
            if nj_res.e_fm > 1e-15
            else 0.0
        )

    # Kiem tra khung cay Hybrid (NJ) co trung cay toi uu vet can cua FM khong
    rf_hybrid_vs_fm: int | None = None
    same_topology_as_fm: bool | None = None
    if fm_res is not None:
        rf_info = robinson_foulds(hybrid_res, fm_res)
        rf_hybrid_vs_fm = rf_info["rf"]
        same_topology_as_fm = rf_info["same_topology"]

    # So sanh RF voi cay chuan 6 loai (chi tinh khi dung tap 6 loai nghien cuu)
    rf_nj_vs_ref: int | None = None
    rf_hybrid_vs_ref: int | None = None
    rf_fm_vs_ref: int | None = None
    expected_6 = {"Homo_sap", "Pan_tro", "Gor_gor", "Pon_abe", "Mac_mul", "Bos_tau"}
    if reference_tree is not None and dm.n_taxa == 6 and set(dm.labels) == expected_6:
        rf_nj_vs_ref = robinson_foulds(nj_res, reference_tree)["rf"]
        rf_hybrid_vs_ref = robinson_foulds(hybrid_res, reference_tree)["rf"]
        if fm_res is not None:
            rf_fm_vs_ref = robinson_foulds(fm_res, reference_tree)["rf"]

    return {
        "gene": dm.gene,
        "model": dm.model,
        "gap_mode": dm.gap_mode,
        "n_taxa": dm.n_taxa,
        "non_negative": non_negative,
        "nj": nj_res,
        "hybrid": hybrid_res,
        "fm": fm_res,
        "fm_top": fm_top,
        "efm_reduction_pct": efm_reduction_pct,
        "rf_hybrid_vs_fm": rf_hybrid_vs_fm,
        "same_topology_as_fm": same_topology_as_fm,
        "rf_nj_vs_ref": rf_nj_vs_ref,
        "rf_hybrid_vs_ref": rf_hybrid_vs_ref,
        "rf_fm_vs_ref": rf_fm_vs_ref,
    }

