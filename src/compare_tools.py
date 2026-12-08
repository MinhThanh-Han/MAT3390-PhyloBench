from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from Bio import Phylo
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor, _DistanceMatrix

from .distances import to_phylip
from .interfaces import DistanceMatrix, TreeResult
from .metrics import compare_trees, count_negative_branches, evaluate_wls_fit
from .newick import TreeNode

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"


def find_phylip_tool(program: str) -> str | None:
    """Tim neighbor/fitch trong thu muc tools/ truoc, sau do tim trong PATH."""
    if program not in ("neighbor", "fitch"):
        raise ValueError(f"Chi ho tro 'neighbor' hoac 'fitch', nhan duoc '{program}'.")

    for candidate in (TOOLS_DIR / f"{program}.exe", TOOLS_DIR / program):
        if candidate.exists():
            return str(candidate)
    return shutil.which(program)

def run_biopython_nj(dm: DistanceMatrix) -> TreeResult:
    """Chay Neighbor-Joining chuan cua Biopython (Bio.Phylo) tu DistanceMatrix."""
    lower = [[dm.matrix[i][j] for j in range(i + 1)] for i in range(dm.n_taxa)]
    bio_dm = _DistanceMatrix(names=list(dm.labels), matrix=lower)

    t0 = time.perf_counter()
    bio_tree = DistanceTreeConstructor().nj(bio_dm)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    buf = io.StringIO()
    Phylo.write(bio_tree, buf, "newick")
    newick = buf.getvalue().strip()

    fit = evaluate_wls_fit(newick, dm)
    return TreeResult(
        method="biopython_nj",
        newick=newick,
        e_fm=fit["e_fm"],
        percent_sd=fit["percent_sd"],
        percent_sd_phylip=fit["percent_sd_phylip"],
        n_negative_branches=count_negative_branches(newick),
        runtime_ms=runtime_ms,
    )

def run_phylip(
    dm: DistanceMatrix,
    program: str = "neighbor",
) -> TreeResult | None:
    """Chay PHYLIP (neighbor hoac fitch) trong thu muc tam. Tra ve None neu chua cai."""
    exe = find_phylip_tool(program)
    if exe is None:
        return None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        # PHYLIP mac dinh doc ma tran tu file ten co dinh 'infile'
        (tmp / "infile").write_text(to_phylip(dm), encoding="utf-8")

        t0 = time.perf_counter()
        subprocess.run(
            [exe],
            input="Y\n",            # Xac nhan chay voi thiet lap mac dinh cua PHYLIP
            cwd=tmp,
            text=True,
            capture_output=True,
            check=True,
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        outtree = tmp / "outtree"
        if not outtree.exists():
            raise RuntimeError(f"PHYLIP {program} khong sinh ra file outtree.")
        newick = "".join(outtree.read_text(encoding="utf-8").split())

    fit = evaluate_wls_fit(newick, dm)
    return TreeResult(
        method=f"phylip_{program}",
        newick=newick,
        e_fm=fit["e_fm"],
        percent_sd=fit["percent_sd"],
        percent_sd_phylip=fit["percent_sd_phylip"],
        n_negative_branches=count_negative_branches(newick),
        runtime_ms=runtime_ms,
    )


def compare_against_external(
    dm: DistanceMatrix,
    custom_tree: TreeResult | TreeNode | str,
    *,
    method_type: str = "nj",
    include_phylip: bool = True,
) -> list[dict[str, Any]]:
    """Doi chieu cay tu cai dat (M4 NJ hoac M5 FM) voi Bio.Phylo va PHYLIP."""
    mtype = method_type.strip().lower()
    if mtype not in ("nj", "fm"):
        raise ValueError("method_type chi nhan 'nj' hoac 'fm'.")

    custom_fit = evaluate_wls_fit(custom_tree, dm)
    custom_label = custom_tree.method if isinstance(custom_tree, TreeResult) else f"custom_{mtype}"

    # Danh sach cong cu chuan can doi chieu tuong ung voi NJ hay FM
    refs: list[tuple[str, TreeResult | None]] = []
    if mtype == "nj":
        refs.append(("biopython_nj", run_biopython_nj(dm)))
        if include_phylip:
            refs.append(("phylip_neighbor", run_phylip(dm, "neighbor")))
    else:
        if include_phylip:
            refs.append(("phylip_fitch", run_phylip(dm, "fitch")))

    rows: list[dict[str, Any]] = []
    for ref_name, ref_res in refs:
        base = {
            "gene": dm.gene,
            "model": dm.model,
            "gap_mode": dm.gap_mode,
            "custom_method": custom_label,
            "reference_tool": ref_name,
        }
        if ref_res is None:
            rows.append({**base, "status": "SKIPPED (chua cai PHYLIP)"})
            continue

        cmp = compare_trees(custom_tree, ref_res)
        rows.append({
            **base,
            "status": "OK",
            "rf": cmp["rf"],
            "same_topology": cmp["same_topology"],
            "max_pairwise_dist_diff": cmp["max_pairwise_dist_diff"],
            "custom_e_fm": custom_fit["e_fm"],
            "ref_e_fm": ref_res.e_fm,
            "custom_sd_phylip": custom_fit["percent_sd_phylip"],
            "ref_sd_phylip": ref_res.percent_sd_phylip,
        })
    return rows

        