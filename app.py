"""MAT3390-PhyloBench: Ung dung web tuong tac (Streamlit) – giao dien gon, truc quan cho demo."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark import benchmark_scaling, make_synthetic_dm, run_full_experiment
from src.bootstrap import format_bipartition, run_bootstrap
from src.compare_tools import compare_against_external
from src.distances import compute_distance_matrix, distance_matrix_from_file, to_phylip
from src.fm import run_fm
from src.hybrid import compare_nj_hybrid_fm, run_hybrid
from src.interfaces import DistanceMatrix
from src.metrics import REF_TREE_6, robinson_foulds
from src.msa_io import complete_deletion, read_msa
from src.newick import (
    parse_newick,
    plot_rooted_tree,
    plot_unrooted_tree,
    root_tree_by_outgroup,
)
from src.nj import format_logs, run_nj

MSA_DIR = ROOT / "data_M1_tinsinh" / "data" / "msa"
GENES = ("MT-CYB", "COI", "16S", "HBB")
MODELS = ("p", "jc69", "k2p")
MODEL_LABELS = {"p": "p-distance", "jc69": "JC69", "k2p": "K2P"}
GAP_MODES = ("complete", "pairwise")
GAP_LABELS = {"complete": "Complete", "pairwise": "Pairwise"}

METHOD_COLORS = {
    "NJ (M4)": "#64748b",
    "Hybrid-WLS (M6)": "#0284c7",
    "Hybrid-NNLS (M6)": "#0d9488",
    "FM-WLS (M5)": "#f59e0b",
    "FM-NNLS (M5)": "#e11d48",
}

st.set_page_config(
    page_title="MAT3390 – PhyloBench",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS – gon gang, nhieu mau sac khoa hoc, noi bat khi trinh chieu demo
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #0369a1 55%, #0d9488 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(3, 105, 161, 0.18);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.35rem 0 0.75rem 0;
        font-size: 0.96rem;
        color: #e0f2fe;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
    .pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        color: #ffffff;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0284c7;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] { font-weight: 600; color: #475569; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #f1f5f9;
        padding: 0.35rem;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.45rem 1rem;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: #0284c7 !important;
        color: #ffffff !important;
    }
    .section-tag {
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.18rem 0.65rem;
        border-radius: 6px;
        margin-bottom: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .sidebar-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0d9488;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        font-size: 0.88rem;
        margin-bottom: 0.8rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached computations & Styling helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_msa_summary() -> pd.DataFrame:
    rows = []
    for gene in GENES:
        msa = read_msa(MSA_DIR / f"{gene}.fasta", gene=gene)
        msa_comp = complete_deletion(msa)
        n_gaps = sum(seq.count("-") for seq in msa.sequences)
        n_ambig = sum(sum(1 for ch in seq if ch not in "ACGT-") for seq in msa.sequences)
        rows.append(
            {
                "Gen": gene,
                "Nhóm": "Ty thể" if gene != "HBB" else "Nhân",
                "MSA (bp)": msa.length,
                "Complete (bp)": msa_comp.length,
                "Cột loại": msa.length - msa_comp.length,
                "Gap (-)": n_gaps,
                "Mơ hồ (N)": n_ambig,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def get_dm(gene: str, model: str, gap_mode: str) -> DistanceMatrix:
    return distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", model=model, gap_mode=gap_mode, gene=gene)


@st.cache_data(show_spinner=False)
def get_gene_comparison(gene: str, model: str, gap_mode: str) -> dict:
    dm = get_dm(gene, model, gap_mode)
    return {
        "dm": dm,
        "wls": compare_nj_hybrid_fm(dm, non_negative=False),
        "nnls": compare_nj_hybrid_fm(dm, non_negative=True),
    }


@st.cache_data(show_spinner="Đang tổng hợp 24 ma trận...")
def get_all_24_experiment() -> dict:
    return run_full_experiment(MSA_DIR, top_k=10)


@st.cache_data(show_spinner="Đang đo thời gian & RAM (n = 4..10)...")
def get_scaling_benchmark() -> list[dict]:
    return benchmark_scaling(sizes=(4, 5, 6, 7, 8, 10), max_fm_taxa=7, noise=0.03, n_repeats=3, seed=42)


@st.cache_data(show_spinner=False)
def get_biopython_check(model: str, gap_mode: str) -> pd.DataFrame:
    rows = []
    for gene in GENES:
        dm = get_dm(gene, model, gap_mode)
        nj_res = run_nj(dm)
        bio = compare_against_external(dm, nj_res, method_type="nj", include_phylip=False)[0]
        rows.append(
            {
                "Gen": gene,
                "RF vs Bio": bio["rf"],
                "Lệch nhánh max": f"{bio['max_pairwise_dist_diff']:.2e}",
                "%SD (M4)": round(bio["custom_sd_phylip"], 2),
                "%SD (Bio)": round(bio["ref_sd_phylip"], 2),
            }
        )
    return pd.DataFrame(rows)


def dm_to_dataframe(dm: DistanceMatrix) -> pd.DataFrame:
    return pd.DataFrame(dm.matrix, index=dm.labels, columns=dm.labels)


def _style_rf(val: str) -> str:
    if str(val).startswith("0/"):
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    return "background-color: #ffedd5; color: #9a3412; font-weight: 700;"


def _style_yes_no(val: str) -> str:
    if val == "Có":
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    return "background-color: #fef3c7; color: #92400e; font-weight: 600;"


def _style_neg(val: int) -> str:
    if val == 0:
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"


def plot_distance_heatmap(dm: DistanceMatrix) -> plt.Figure:
    mat = np.array(dm.matrix, dtype=float)
    n = len(dm.labels)
    fig, ax = plt.subplots(figsize=(6.0, 4.8), dpi=130)
    im = ax.imshow(mat, cmap="PuBuGn")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(dm.labels, rotation=28, ha="right", fontsize=10, fontweight="bold")
    ax.set_yticklabels(dm.labels, fontsize=10, fontweight="bold")
    vmax = float(np.max(mat)) if np.max(mat) > 0 else 1.0
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            color = "white" if val > 0.56 * vmax else "#0f172a"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=color, fontsize=8.8, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        f"{dm.gene} • {MODEL_LABELS.get(dm.model, dm.model)} • {GAP_LABELS.get(dm.gap_mode, dm.gap_mode)}",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    fig.tight_layout()
    return fig


def plot_msa_bar(df_msa: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.3), dpi=130)
    genes = df_msa["Gen"].tolist()
    kept = df_msa["Complete (bp)"].tolist()
    dropped = df_msa["Cột loại"].tolist()
    x = np.arange(len(genes))
    ax.bar(x, kept, color="#0284c7", label="Giữ lại (Complete)", width=0.52)
    ax.bar(x, dropped, bottom=kept, color="#f97316", label="Cột chứa gap/N", width=0.52)
    for i, (k, d) in enumerate(zip(kept, dropped)):
        ax.text(i, k + d + 25, f"{k + d} bp", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(genes, fontsize=10, fontweight="bold")
    ax.set_ylabel("Độ dài (bp)", fontsize=9.5)
    ax.set_ylim(0, max(k + d for k, d in zip(kept, dropped)) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    return fig


def plot_efm_compare_bar(rows_data: list[tuple[str, float]]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 2.7), dpi=130)
    names = [r[0] for r in rows_data]
    vals = [r[1] for r in rows_data]
    colors = [METHOD_COLORS.get(n, "#0284c7") for n in names]
    y = np.arange(len(names))
    bars = ax.barh(y, vals, color=colors, height=0.58, alpha=0.92)
    vmax = max(vals) if max(vals) > 0 else 1.0
    for bar, v in zip(bars, vals):
        ax.text(v + vmax * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.6f}", va="center", fontsize=9, fontweight="bold", color="#0f172a")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, vmax * 1.24)
    ax.set_xlabel("Sai số E_FM (càng nhỏ càng khớp)", fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def render_tree_figure(
    newick: str,
    title: str,
    *,
    rooted: bool = True,
    outgroup: str | None = "Bos_tau",
    show_branch_lengths: bool = True,
    branch_color: str = "#0f172a",
) -> plt.Figure:
    tree = parse_newick(newick)
    if rooted and outgroup and outgroup in tree.leaves():
        tree_to_draw = root_tree_by_outgroup(tree, outgroup=outgroup)
        fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=130)
        plot_rooted_tree(
            tree_to_draw,
            ax=ax,
            outgroup=outgroup,
            show_branch_lengths=show_branch_lengths,
            branch_color=branch_color,
            outgroup_color="#e11d48",
            font_size=10.5,
            title=title,
        )
    else:
        fig, ax = plt.subplots(figsize=(7.4, 6.0), dpi=130)
        plot_unrooted_tree(
            tree,
            ax=ax,
            outgroup=outgroup if (outgroup and outgroup in tree.leaves()) else None,
            show_branch_lengths=show_branch_lengths,
            branch_color=branch_color,
            outgroup_color="#e11d48",
            font_size=10.5,
            title=title,
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar (gon & sach)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🧬 MAT3390 – PhyloBench")
    st.markdown(
        """
<div class="sidebar-card">
<b>Thành viên nhóm</b><br>
• Hán Minh Thành (<code>24001699</code>)<br>
• Nguyễn Thế Tráng (<code>24001710</code>)<br>
• Bùi Tiến Thành (<code>24001698</code>)
</div>
<div class="sidebar-card" style="border-left-color:#0284c7;">
<b>Cây chuẩn (Outgroup: Bos_tau)</b><br>
<code>(((((Homo, Pan), Gor), Pon), Mac), Bos)</code>
</div>
""",
        unsafe_allow_html=True,
    )
    st.success("Trạng thái: 10/10 Module • 188/188 Tests")


# ---------------------------------------------------------------------------
# Hero Banner & Tabs
# ---------------------------------------------------------------------------

st.markdown(
    """
<div class="hero-banner">
    <h1>🧬 PhyloBench – NJ vs Fitch-Margoliash vs Hybrid</h1>
    <p>So sánh định lượng xây dựng cây phát sinh chủng loại từ dữ liệu DNA thực tế (MAT3390)</p>
    <div class="pill-row">
        <span class="pill">4 Gen × 6 Loài (NCBI)</span>
        <span class="pill">3 Mô hình: p • JC69 • K2P</span>
        <span class="pill">NJ O(n³) • FM (2n−5)!! • Hybrid WLS/NNLS</span>
        <span class="pill">Pipeline M1 → M10</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🧬 Dữ liệu & Ma trận",
        "🌳 So sánh Cây (NJ • FM • Hybrid)",
        "📊 Tổng hợp • Bootstrap • Benchmark",
        "🧪 Demo trực tiếp",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: Data & Distance Matrices
# ---------------------------------------------------------------------------

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gen", "4", "3 ty thể • 1 nhân")
    c2.metric("Loài", "6", "Outgroup: Bos_tau")
    c3.metric("Trình tự DNA", "24", "NCBI GenBank")
    c4.metric("Ma trận M3", "24", "4 × 3 × 2")

    st.markdown('<span class="section-tag">M1 – M2 • Dữ liệu MSA</span>', unsafe_allow_html=True)
    df_msa = load_msa_summary()
    m_left, m_right = st.columns([1.15, 1.0])
    with m_left:
        st.dataframe(df_msa, width="stretch", hide_index=True)
    with m_right:
        fig_msa = plot_msa_bar(df_msa)
        st.pyplot(fig_msa)
        plt.close(fig_msa)

    st.markdown('<span class="section-tag">M3 • Ma trận khoảng cách</span>', unsafe_allow_html=True)
    col_g, col_m, col_gap = st.columns(3)
    t1_gene = col_g.selectbox("Gen", GENES, index=2, key="t1_gene")
    t1_model = col_m.selectbox("Mô hình", MODELS, index=2, format_func=lambda k: MODEL_LABELS[k], key="t1_model")
    t1_gap = col_gap.selectbox("Xử lý gap/N", GAP_MODES, index=1, format_func=lambda k: GAP_LABELS[k], key="t1_gap")

    dm_t1 = get_dm(t1_gene, t1_model, t1_gap)
    df_dm = dm_to_dataframe(dm_t1)

    left, right = st.columns([1.05, 1.0])
    with left:
        st.dataframe(
            df_dm.style.format("{:.5f}").background_gradient(cmap="PuBuGn", axis=None),
            width="stretch",
        )
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇ Tải CSV",
            df_dm.to_csv().encode("utf-8"),
            file_name=f"{t1_gene}_{t1_model}_{t1_gap}.csv",
            mime="text/csv",
            width="stretch",
        )
        dl2.download_button(
            "⬇ Tải PHYLIP (.phy)",
            to_phylip(dm_t1).encode("utf-8"),
            file_name=f"{t1_gene}_{t1_model}_{t1_gap}.phy",
            mime="text/plain",
            width="stretch",
        )
    with right:
        fig_hm = plot_distance_heatmap(dm_t1)
        st.pyplot(fig_hm)
        plt.close(fig_hm)


# ---------------------------------------------------------------------------
# TAB 2: Tree Reconstruction & Comparison
# ---------------------------------------------------------------------------

with tab2:
    c_g, c_m, c_gap, c_style, c_len = st.columns([0.9, 0.9, 0.9, 1.25, 0.85])
    t2_gene = c_g.selectbox("Gen", GENES, index=3, key="t2_gene")
    t2_model = c_m.selectbox("Mô hình", MODELS, index=2, format_func=lambda k: MODEL_LABELS[k], key="t2_model")
    t2_gap = c_gap.selectbox("Gap/N", GAP_MODES, index=1, format_func=lambda k: GAP_LABELS[k], key="t2_gap")
    tree_view = c_style.selectbox("Kiểu cây", ("Định gốc (Bos_tau)", "Không gốc (Equal-Angle)"), key="t2_view")
    show_lens = c_len.toggle("Nhãn nhánh", value=True, key="t2_lens")

    bundle = get_gene_comparison(t2_gene, t2_model, t2_gap)
    cw, cn = bundle["wls"], bundle["nnls"]
    nj_r, hw_r, hn_r, fw_r, fn_r = cw["nj"], cw["hybrid"], cn["hybrid"], cw["fm"], cn["fm"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RF (NJ / Hybrid)", f"{cw['rf_hybrid_vs_ref']}/6", "Khớp chuẩn" if cw["rf_hybrid_vs_ref"] == 0 else "Lệch 1 nhánh")
    k2.metric("RF (FM-WLS)", f"{cw['rf_fm_vs_ref']}/6", "Trùng NJ" if cw["same_topology_as_fm"] else "Khác khung NJ")
    k3.metric("Hybrid giảm E_FM", f"-{cw['efm_reduction_pct']:.1f}%", f"{nj_r.e_fm:.5f} → {hw_r.e_fm:.5f}")
    k4.metric("Tối ưu toàn cục (FM)", f"{fw_r.e_fm:.5f}", f"Nhánh âm NNLS: {hn_r.n_negative_branches}")

    t_left, t_right = st.columns([1.25, 1.0])
    with t_left:
        df_cmp = pd.DataFrame(
            [
                {"Thuật toán": "NJ (M4)", "RF": f"{cw['rf_nj_vs_ref']}/6", "E_FM": nj_r.e_fm, "%SD": nj_r.percent_sd, "Nhánh âm": nj_r.n_negative_branches, "ms": nj_r.runtime_ms},
                {"Thuật toán": "Hybrid-WLS (M6)", "RF": f"{cw['rf_hybrid_vs_ref']}/6", "E_FM": hw_r.e_fm, "%SD": hw_r.percent_sd, "Nhánh âm": hw_r.n_negative_branches, "ms": hw_r.runtime_ms},
                {"Thuật toán": "Hybrid-NNLS (M6)", "RF": f"{cn['rf_hybrid_vs_ref']}/6", "E_FM": hn_r.e_fm, "%SD": hn_r.percent_sd, "Nhánh âm": hn_r.n_negative_branches, "ms": hn_r.runtime_ms},
                {"Thuật toán": "FM-WLS (M5)", "RF": f"{cw['rf_fm_vs_ref']}/6", "E_FM": fw_r.e_fm, "%SD": fw_r.percent_sd, "Nhánh âm": fw_r.n_negative_branches, "ms": fw_r.runtime_ms},
                {"Thuật toán": "FM-NNLS (M5)", "RF": f"{cn['rf_fm_vs_ref']}/6", "E_FM": fn_r.e_fm, "%SD": fn_r.percent_sd, "Nhánh âm": fn_r.n_negative_branches, "ms": fn_r.runtime_ms},
            ]
        )
        styled_cmp = (
            df_cmp.style.format({"E_FM": "{:.6f}", "%SD": "{:.2f}%", "ms": "{:.2f}"})
            .map(_style_rf, subset=["RF"])
            .map(_style_neg, subset=["Nhánh âm"])
            .background_gradient(subset=["E_FM"], cmap="YlGn_r")
        )
        st.dataframe(styled_cmp, width="stretch", hide_index=True)

    with t_right:
        fig_efm = plot_efm_compare_bar(
            [
                ("NJ (M4)", nj_r.e_fm),
                ("Hybrid-WLS (M6)", hw_r.e_fm),
                ("Hybrid-NNLS (M6)", hn_r.e_fm),
                ("FM-WLS (M5)", fw_r.e_fm),
                ("FM-NNLS (M5)", fn_r.e_fm),
            ]
        )
        st.pyplot(fig_efm)
        plt.close(fig_efm)

    is_rooted = tree_view.startswith("Định gốc")
    method_options = {
        "NJ (M4)": (nj_r, "#1e3a8a"),
        "Hybrid-WLS (M6)": (hw_r, "#0284c7"),
        "Hybrid-NNLS (M6)": (hn_r, "#0f766e"),
        "FM-WLS (M5)": (fw_r, "#b45309"),
        "FM-NNLS (M5)": (fn_r, "#be123c"),
    }
    p_left, p_right = st.columns(2)
    with p_left:
        m_left = st.selectbox("Cây trái", list(method_options.keys()), index=0, key="m_left")
        r_left, col_l = method_options[m_left]
        rf_l = robinson_foulds(r_left, REF_TREE_6)["rf"]
        fig_l = render_tree_figure(
            r_left.newick,
            f"{t2_gene} • {m_left} | RF={rf_l}/6 | E_FM={r_left.e_fm:.5f}",
            rooted=is_rooted,
            show_branch_lengths=show_lens,
            branch_color=col_l,
        )
        st.pyplot(fig_l)
        plt.close(fig_l)
    with p_right:
        m_right = st.selectbox("Cây phải", list(method_options.keys()), index=2, key="m_right")
        r_right, col_r = method_options[m_right]
        rf_r = robinson_foulds(r_right, REF_TREE_6)["rf"]
        fig_r = render_tree_figure(
            r_right.newick,
            f"{t2_gene} • {m_right} | RF={rf_r}/6 | E_FM={r_right.e_fm:.5f}",
            rooted=is_rooted,
            show_branch_lengths=show_lens,
            branch_color=col_r,
        )
        st.pyplot(fig_r)
        plt.close(fig_r)

    with st.expander("🏆 Top 10 cây tốt nhất trong 105 cây của FM (M5)"):
        top_mode = st.radio(
            "Chế độ xếp hạng FM",
            ("FM-NNLS (không nhánh âm – khuyên dùng)", "FM-WLS (không ràng buộc)"),
            horizontal=True,
            key="top10_mode",
        )
        top_list = cn["fm_top"] if "NNLS" in top_mode else cw["fm_top"]
        best_e = top_list[0].e_fm
        top_df = pd.DataFrame(
            [
                {
                    "Hạng": f"#{rank}",
                    "RF vs chuẩn": f"{robinson_foulds(tr, REF_TREE_6)['rf']}/6",
                    "E_FM": tr.e_fm,
                    "Hơn hạng #1": tr.e_fm - best_e,
                    "%SD": tr.percent_sd,
                    "Nhánh âm": tr.n_negative_branches,
                }
                for rank, tr in enumerate(top_list, 1)
            ]
        )
        tl, tr_col = st.columns([1.15, 1.0])
        with tl:
            st.dataframe(
                top_df.style.format({"E_FM": "{:.5f}", "Hơn hạng #1": "+{:.5f}", "%SD": "{:.2f}%"})
                .map(_style_rf, subset=["RF vs chuẩn"])
                .map(_style_neg, subset=["Nhánh âm"])
                .background_gradient(subset=["E_FM"], cmap="YlGn_r"),
                width="stretch",
                hide_index=True,
            )
        with tr_col:
            fig_top, ax_top = plt.subplots(figsize=(6.2, 4.1), dpi=130)
            ranks_lbl = [f"#{i}" for i in range(1, len(top_list) + 1)]
            efms_t = [tr.e_fm for tr in top_list]
            rfs_t = [robinson_foulds(tr, REF_TREE_6)["rf"] for tr in top_list]
            cols_t = ["#16a34a" if rf == 0 else "#f97316" for rf in rfs_t]
            y_t = np.arange(len(top_list))
            ax_top.barh(y_t, efms_t, color=cols_t, height=0.62, alpha=0.9)
            vmax_t = max(efms_t) if max(efms_t) > 0 else 1.0
            for i, (val, rf) in enumerate(zip(efms_t, rfs_t)):
                ax_top.text(val + vmax_t * 0.02, i, f"{val:.4f} (RF={rf}/6)", va="center", fontsize=8.3, fontweight="bold")
            ax_top.set_yticks(y_t)
            ax_top.set_yticklabels(ranks_lbl, fontsize=9, fontweight="bold")
            ax_top.invert_yaxis()
            ax_top.set_xlim(0, vmax_t * 1.42)
            ax_top.set_xlabel("Sai số E_FM (xanh lá = đúng cây chuẩn, cam = lệch chuẩn)", fontsize=8.8)
            ax_top.set_title(f"Top 10 cây tốt nhất – {t2_gene}", fontsize=10.5, fontweight="bold")
            ax_top.grid(axis="x", linestyle="--", alpha=0.35)
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            fig_top.tight_layout()
            st.pyplot(fig_top)
            plt.close(fig_top)

    with st.expander("🔍 Nhật ký từng vòng tính ma trận Q của NJ (M4)"):
        st.caption(
            "Lưu ý: Ma trận tiêu chí Q(i, j) = (n − 2)·D(i, j) − rᵢ − rⱼ luôn mang dấu âm; "
            "cặp nào có Q âm nhất (nhỏ nhất) sẽ được NJ chọn gộp trước ở mỗi vòng."
        )
        for step in nj_r.logs:
            if step.get("final"):
                bl = step["branch_lengths"]
                st.success(
                    "**Bước cuối (n = 3):** Nối 3 nút còn lại vào tâm `V` → "
                    + ", ".join(f"`d({nd}, V) = {ln:.4f}`" for nd, ln in bl.items())
                )
            else:
                pa, pb = step["pair"]
                bl = step["branch_lengths"]
                u_name = step["new_node"]
                st.markdown(
                    f"**Vòng {step['step']} (n = {step['n_nodes']}):** "
                    f"Chọn cặp **`({pa}, {pb})`** "
                    f"(Q nhỏ nhất = **`{step['q_min']:.4f}`**) → tạo nút **`{u_name}`** "
                    f"(`d({pa}, {u_name}) = {bl[pa]:.4f}`, `d({pb}, {u_name}) = {bl[pb]:.4f}`)"
                )
                q_df = pd.DataFrame(step["Q"], index=step["nodes"], columns=step["nodes"])
                st.dataframe(
                    q_df.style.format("{:.4f}").background_gradient(cmap="Blues_r", axis=None),
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# TAB 3: Full 24 Summary, Bootstrap, Bio.Phylo & Scaling Benchmark
# ---------------------------------------------------------------------------

with tab3:
    st.markdown('<span class="section-tag">1 • Tổng hợp 24 tổ hợp thực nghiệm</span>', unsafe_allow_html=True)
    if st.button("▶ Tải bảng 24 tổ hợp (4 gen × 3 mô hình × 2 gap)", type="primary", key="btn_24"):
        st.session_state["show_24"] = True
    if st.session_state.get("show_24", False):
        exp_all = get_all_24_experiment()
        table_24 = pd.DataFrame(
            [
                {
                    "Gen": r["gene"],
                    "Mô hình": MODEL_LABELS[r["model"]],
                    "Gap": GAP_LABELS[r["gap_mode"]],
                    "RF(NJ)": f"{r['rf_nj_ref']}/6",
                    "RF(FM)": f"{r['rf_fm_wls_ref']}/6",
                    "Trùng FM": "Có" if r["same_topology_hyb_fm"] else "Không",
                    "E_NJ": r["nj"].e_fm,
                    "E_HybW": r["hybrid_wls"].e_fm,
                    "E_FMW": r["fm_wls"].e_fm,
                    "Giảm (%)": r["efm_reduction_pct"],
                }
                for r in exp_all["records"]
            ]
        )
        styled_24 = (
            table_24.style.format({"E_NJ": "{:.5f}", "E_HybW": "{:.5f}", "E_FMW": "{:.5f}", "Giảm (%)": "{:.1f}%"})
            .map(_style_rf, subset=["RF(NJ)", "RF(FM)"])
            .map(_style_yes_no, subset=["Trùng FM"])
            .background_gradient(subset=["Giảm (%)"], cmap="Greens")
        )
        st.dataframe(styled_24, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown('<span class="section-tag">2 • Bootstrap (M8)</span>', unsafe_allow_html=True)
    bc1, bc2, bc3, bc4 = st.columns(4)
    b_gene = bc1.selectbox("Gen", GENES, index=2, key="b_gene")
    b_method = bc2.selectbox("Thuật toán", ("NJ (M4)", "Hybrid-NNLS (M6)", "FM-WLS (M5)"), key="b_method")
    b_reps = bc3.slider("Số lần lặp (B)", min_value=50, max_value=300, value=100, step=50, key="b_reps")
    b_gap = bc4.selectbox("Gap", GAP_MODES, index=1, format_func=lambda k: GAP_LABELS[k], key="b_gap")

    if st.button("▶ Chạy Bootstrap", type="primary", key="run_boot_btn"):
        msa_b = read_msa(MSA_DIR / f"{b_gene}.fasta", gene=b_gene)
        if b_method.startswith("NJ"):
            tree_fn = run_nj
        elif b_method.startswith("Hybrid"):
            tree_fn = lambda d: run_hybrid(d, non_negative=True)
        else:
            tree_fn = lambda d: run_fm(d, non_negative=False, top_k=1)[0]

        with st.spinner(f"Đang chạy Bootstrap B = {b_reps} trên {b_gene}..."):
            boot = run_bootstrap(msa_b, tree_fn, model="k2p", gap_mode=b_gap, n_replicates=b_reps, seed=42)

        m1, m2, m3 = st.columns(3)
        m1.metric("Mẫu hợp lệ", f"{boot['n_success']}/{boot['n_replicates']}")
        m2.metric("(Homo_sap, Pan_tro)", f"{boot['target_support'].get('Homo_Pan', 0.0):.1f}%")
        m3.metric("((Homo, Pan), Gor)", f"{boot['target_support'].get('Homo_Pan_Gorilla', 0.0):.1f}%")

        top_bps = sorted(boot["support_pct"].items(), key=lambda kv: -kv[1])[:6]
        bl, br = st.columns([1.15, 1.0])
        with bl:
            bp_df = pd.DataFrame([{"Phân hoạch": format_bipartition(bp), "Hỗ trợ (%)": pct} for bp, pct in top_bps])
            st.dataframe(
                bp_df.style.format({"Hỗ trợ (%)": "{:.1f}%"}).background_gradient(subset=["Hỗ trợ (%)"], cmap="YlGn"),
                width="stretch",
                hide_index=True,
            )
        with br:
            fig_bp, ax_bp = plt.subplots(figsize=(6.2, 3.2), dpi=130)
            labels_bp = [format_bipartition(bp).split("|")[0].strip() for bp, _ in top_bps]
            vals_bp = [pct for _, pct in top_bps]
            cols_bp = ["#16a34a" if v >= 70 else "#f59e0b" for v in vals_bp]
            y_bp = np.arange(len(vals_bp))
            ax_bp.barh(y_bp, vals_bp, color=cols_bp, height=0.58)
            for i, v in enumerate(vals_bp):
                ax_bp.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
            ax_bp.axvline(70, color="#15803d", linestyle="--", lw=1.2, alpha=0.8)
            ax_bp.set_yticks(y_bp)
            ax_bp.set_yticklabels(labels_bp, fontsize=8.5)
            ax_bp.invert_yaxis()
            ax_bp.set_xlim(0, 115)
            ax_bp.set_xlabel("Tỷ lệ hỗ trợ (%)")
            ax_bp.spines["top"].set_visible(False)
            ax_bp.spines["right"].set_visible(False)
            fig_bp.tight_layout()
            st.pyplot(fig_bp)
            plt.close(fig_bp)

    st.markdown("---")
    col_bio, col_bench = st.columns([0.95, 1.4])
    with col_bio:
        st.markdown('<span class="section-tag">3 • Đối chiếu Bio.Phylo (M9)</span>', unsafe_allow_html=True)
        df_bio = get_biopython_check("k2p", "pairwise")
        st.dataframe(df_bio, width="stretch", hide_index=True)

    with col_bench:
        st.markdown('<span class="section-tag">4 • Benchmark Thời gian & RAM (M10)</span>', unsafe_allow_html=True)
        if st.button("▶ Chạy benchmark n = 4..10", key="btn_bench"):
            st.session_state["show_bench"] = True
        if st.session_state.get("show_bench", False):
            bench_rows = get_scaling_benchmark()
            by_nm = {(r["n_taxa"], r["method"]): r for r in bench_rows}
            sizes = (4, 5, 6, 7, 8, 10)
            fig_b, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=130)
            styles = {
                "nj": ("NJ", "o-", "#1e40af"),
                "hybrid_wls": ("Hybrid-WLS", "s-", "#0284c7"),
                "hybrid_nnls": ("Hybrid-NNLS", "^--", "#0d9488"),
                "fm_wls": ("FM-WLS", "D-", "#f59e0b"),
                "fm_nnls": ("FM-NNLS", "v--", "#e11d48"),
            }
            for mk, (lbl, fmt, col) in styles.items():
                xs = [n for n in sizes if not by_nm[(n, mk)]["skipped"]]
                ax1.semilogy(xs, [by_nm[(n, mk)]["runtime_ms"] for n in xs], fmt, color=col, lw=2.0, label=lbl)
                ax2.plot(xs, [by_nm[(n, mk)]["peak_ram_kb"] for n in xs], fmt, color=col, lw=2.0, label=lbl)
            for ax, yl, tt in ((ax1, "ms (log)", "Thời gian chạy"), (ax2, "KB", "RAM đỉnh")):
                ax.axvline(7.5, color="#94a3b8", linestyle=":", lw=1.4)
                ax.set_xticks(sizes)
                ax.set_xlabel("Số loài n")
                ax.set_ylabel(yl)
                ax.set_title(tt, fontweight="bold")
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.legend(frameon=False, fontsize=8)
            fig_b.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)


# ---------------------------------------------------------------------------
# TAB 4: Live Interactive Demo
# ---------------------------------------------------------------------------

with tab4:
    lab_mode = st.radio(
        "Nguồn dữ liệu",
        ("📐 Ma trận khoảng cách n × n", "📄 Upload file MSA (.fasta)"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if "Ma trận" in lab_mode:
        p1, p2, p3 = st.columns(3)
        if "custom_df" not in st.session_state:
            st.session_state["custom_df"] = pd.DataFrame(
                [[0.0, 6.0, 4.0, 9.0], [6.0, 0.0, 8.0, 15.0], [4.0, 8.0, 0.0, 7.0], [9.0, 15.0, 7.0, 0.0]],
                index=["A", "B", "C", "D"],
                columns=["A", "B", "C", "D"],
            )
        if p1.button("⚡ Ví dụ 4 loài (Mục 4)", width="stretch"):
            st.session_state["custom_df"] = pd.DataFrame(
                [[0.0, 6.0, 4.0, 9.0], [6.0, 0.0, 8.0, 15.0], [4.0, 8.0, 0.0, 7.0], [9.0, 15.0, 7.0, 0.0]],
                index=["A", "B", "C", "D"],
                columns=["A", "B", "C", "D"],
            )
        if p2.button("⚠️ Ca nhánh âm (4 loài)", width="stretch"):
            st.session_state["custom_df"] = pd.DataFrame(
                [[0.0, 7.0, 7.0, 1.0], [7.0, 0.0, 2.0, 12.0], [7.0, 2.0, 0.0, 11.0], [1.0, 12.0, 11.0, 0.0]],
                index=["A", "B", "C", "D"],
                columns=["A", "B", "C", "D"],
            )
        if p3.button("🚀 Mô phỏng 8 loài (Hybrid)", width="stretch"):
            dm8 = make_synthetic_dm(8, noise=0.04, seed=88)
            st.session_state["custom_df"] = dm_to_dataframe(dm8).round(4)

        edited_df = st.data_editor(st.session_state["custom_df"], width="stretch")

        if st.button("▶ Chạy NJ • Hybrid • FM", type="primary"):
            try:
                labels = [str(x) for x in edited_df.columns]
                arr = edited_df.to_numpy(dtype=float)
                n = len(labels)
                sym = np.zeros((n, n), dtype=float)
                for i in range(n):
                    for j in range(i + 1, n):
                        val = float(arr[i, j])
                        if not math.isfinite(val) or val < 0:
                            raise ValueError(f"Ô ({labels[i]}, {labels[j]}) = {val} không hợp lệ.")
                        sym[i, j] = sym[j, i] = val

                dm_custom = DistanceMatrix(labels=labels, matrix=sym.tolist(), model="p", gap_mode="complete", gene="custom")
                c_w = compare_nj_hybrid_fm(dm_custom, non_negative=False, max_fm_taxa=7, reference_tree=None)
                c_n = compare_nj_hybrid_fm(dm_custom, non_negative=True, max_fm_taxa=7, reference_tree=None)

                out_rows = [("NJ (M4)", c_w["nj"]), ("Hybrid-WLS (M6)", c_w["hybrid"]), ("Hybrid-NNLS (M6)", c_n["hybrid"])]
                if c_w["fm"] is not None:
                    out_rows.extend([("FM-WLS (M5)", c_w["fm"]), ("FM-NNLS (M5)", c_n["fm"])])
                else:
                    st.info(f"n = {n} ≥ 8: tự động dùng Hybrid thay cho FM vét cạn.")

                df_out = pd.DataFrame(
                    [
                        {"Thuật toán": name, "E_FM": r.e_fm, "%SD": r.percent_sd, "Nhánh âm": r.n_negative_branches, "ms": r.runtime_ms, "Newick": r.newick}
                        for name, r in out_rows
                    ]
                )
                st.dataframe(
                    df_out.style.format({"E_FM": "{:.6f}", "%SD": "{:.2f}%", "ms": "{:.3f}"})
                    .map(_style_neg, subset=["Nhánh âm"])
                    .background_gradient(subset=["E_FM"], cmap="YlGn_r"),
                    width="stretch",
                    hide_index=True,
                )

                f1, f2 = st.columns(2)
                with f1:
                    fig1 = render_tree_figure(
                        c_w["nj"].newick,
                        f"NJ (M4) | E_FM={c_w['nj'].e_fm:.5f} | Nhánh âm={c_w['nj'].n_negative_branches}",
                        rooted=True,
                        outgroup=labels[-1],
                        branch_color="#1e3a8a",
                    )
                    st.pyplot(fig1)
                    plt.close(fig1)
                with f2:
                    fig2 = render_tree_figure(
                        c_n["hybrid"].newick,
                        f"Hybrid-NNLS (M6) | E_FM={c_n['hybrid'].e_fm:.5f} | Nhánh âm={c_n['hybrid'].n_negative_branches}",
                        rooted=True,
                        outgroup=labels[-1],
                        branch_color="#0f766e",
                    )
                    st.pyplot(fig2)
                    plt.close(fig2)
            except Exception as exc:
                st.error(f"Lỗi: {exc}")

    else:
        uploaded = st.file_uploader("File MSA (.fasta / .fa)", type=["fasta", "fa", "aln"])
        uc1, uc2 = st.columns(2)
        u_model = uc1.selectbox("Mô hình", MODELS, index=2, format_func=lambda k: MODEL_LABELS[k], key="u_model")
        u_gap = uc2.selectbox("Gap/N", GAP_MODES, index=1, format_func=lambda k: GAP_LABELS[k], key="u_gap")

        if uploaded is not None and st.button("▶ Dựng cây từ FASTA", type="primary"):
            try:
                content = uploaded.getvalue().decode("utf-8")
                with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False, encoding="utf-8") as tmp:
                    tmp.write(content)
                    tmp_path = Path(tmp.name)
                try:
                    msa_u = read_msa(tmp_path, gene=uploaded.name)
                finally:
                    tmp_path.unlink(missing_ok=True)

                dm_u = compute_distance_matrix(msa_u, model=u_model, gap_mode=u_gap)
                c_n = compare_nj_hybrid_fm(dm_u, non_negative=True, max_fm_taxa=7, reference_tree=None)

                st.success(f"{msa_u.n_taxa} loài × {msa_u.length} bp • E_FM(Hybrid-NNLS) = {c_n['hybrid'].e_fm:.6f}")
                fig_u = render_tree_figure(
                    c_n["hybrid"].newick,
                    f"Hybrid-NNLS • {uploaded.name} ({MODEL_LABELS[u_model]}, {GAP_LABELS[u_gap]})",
                    rooted=True,
                    outgroup=msa_u.labels[-1],
                    branch_color="#0f766e",
                )
                st.pyplot(fig_u)
                plt.close(fig_u)
                st.download_button(
                    "⬇ Tải Newick",
                    c_n["hybrid"].newick.encode("utf-8"),
                    file_name=f"{Path(uploaded.name).stem}_hybrid_nnls.nwk",
                )
            except Exception as exc:
                st.error(f"Lỗi: {exc}")
