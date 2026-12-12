"""MAT3390-PhyloBench: Web ung dung tuong tac (Streamlit) chay truc tiep tren Cloud 24/7."""

from __future__ import annotations

import io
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
MODEL_LABELS = {"p": "p-distance", "jc69": "Jukes–Cantor (JC69)", "k2p": "Kimura 2-Parameter (K2P)"}
GAP_MODES = ("complete", "pairwise")
GAP_LABELS = {"complete": "Complete deletion", "pairwise": "Pairwise deletion"}

st.set_page_config(
    page_title="MAT3390 – PhyloBench",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached computations (giup web phan hoi tuc thi tren cloud)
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
                "Nhóm": "Ty thể (mtDNA)" if gene != "HBB" else "Nhân (Nuclear)",
                "Số loài": msa.n_taxa,
                "Độ dài MSA (bp)": msa.length,
                "Sau Complete deletion (bp)": msa_comp.length,
                "Cột bị loại": msa.length - msa_comp.length,
                "Tổng ký tự gap (-)": n_gaps,
                "Ký tự mơ hồ (N/IUPAC)": n_ambig,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def get_dm(gene: str, model: str, gap_mode: str) -> DistanceMatrix:
    return distance_matrix_from_file(MSA_DIR / f"{gene}.fasta", model=model, gap_mode=gap_mode, gene=gene)


@st.cache_data(show_spinner=False)
def get_gene_comparison(gene: str, model: str, gap_mode: str) -> dict:
    dm = get_dm(gene, model, gap_mode)
    cmp_wls = compare_nj_hybrid_fm(dm, non_negative=False)
    cmp_nnls = compare_nj_hybrid_fm(dm, non_negative=True)
    return {"dm": dm, "wls": cmp_wls, "nnls": cmp_nnls}


@st.cache_data(show_spinner="Đang tổng hợp 24 ma trận thực nghiệm...")
def get_all_24_experiment() -> dict:
    return run_full_experiment(MSA_DIR, top_k=10)


@st.cache_data(show_spinner="Đang chạy benchmark hiệu năng n = 4..10...")
def get_scaling_benchmark() -> list[dict]:
    return benchmark_scaling(sizes=(4, 5, 6, 7, 8, 10), max_fm_taxa=7, noise=0.03, n_repeats=3, seed=42)


@st.cache_data(show_spinner=False)
def get_biopython_check(model: str, gap_mode: str) -> pd.DataFrame:
    rows = []
    for gene in GENES:
        dm = get_dm(gene, model, gap_mode)
        nj_res = run_nj(dm)
        cmp_list = compare_against_external(dm, nj_res, method_type="nj", include_phylip=False)
        bio = cmp_list[0]
        rows.append(
            {
                "Gen": gene,
                "RF (M4 vs Bio.Phylo)": bio["rf"],
                "Trùng topology": "Có" if bio["same_topology"] else "Không",
                "Sai lệch nhánh lớn nhất": f"{bio['max_pairwise_dist_diff']:.2e}",
                "%SD_PHYLIP (M4)": round(bio["custom_sd_phylip"], 3),
                "%SD_PHYLIP (Bio.Phylo)": round(bio["ref_sd_phylip"], 3),
            }
        )
    return pd.DataFrame(rows)


def dm_to_dataframe(dm: DistanceMatrix) -> pd.DataFrame:
    return pd.DataFrame(dm.matrix, index=dm.labels, columns=dm.labels)


def plot_distance_heatmap(dm: DistanceMatrix) -> plt.Figure:
    mat = np.array(dm.matrix, dtype=float)
    n = len(dm.labels)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=130)
    im = ax.imshow(mat, cmap="YlGnBu")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(dm.labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(dm.labels, fontsize=10)
    vmax = float(np.max(mat)) if np.max(mat) > 0 else 1.0
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            color = "white" if val > 0.58 * vmax else "#0f172a"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=color, fontsize=8.8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Khoảng cách tiến hóa")
    ax.set_title(
        f"{dm.gene} | {MODEL_LABELS.get(dm.model, dm.model)} | {GAP_LABELS.get(dm.gap_mode, dm.gap_mode)}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    return fig


def render_tree_figure(
    newick: str,
    title: str,
    *,
    rooted: bool = True,
    outgroup: str | None = "Bos_tau",
    show_branch_lengths: bool = True,
) -> plt.Figure:
    tree = parse_newick(newick)
    if rooted and outgroup and outgroup in tree.leaves():
        tree_to_draw = root_tree_by_outgroup(tree, outgroup=outgroup)
        fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=130)
        plot_rooted_tree(
            tree_to_draw,
            ax=ax,
            outgroup=outgroup,
            show_branch_lengths=show_branch_lengths,
            font_size=10.5,
            title=title,
        )
    else:
        fig, ax = plt.subplots(figsize=(7.4, 6.2), dpi=130)
        plot_unrooted_tree(
            tree,
            ax=ax,
            outgroup=outgroup if (outgroup and outgroup in tree.leaves()) else None,
            show_branch_lengths=show_branch_lengths,
            font_size=10.5,
            title=title,
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🧬 MAT3390 – PhyloBench")
    st.caption("Nhập môn Tin sinh học • Pipeline M1 → M10")
    st.markdown("---")
    st.markdown(
        """
**Nhóm thực hiện:**
- Hán Minh Thành (`24001699`)
- Nguyễn Thế Tráng (`24001710`)
- Bùi Tiến Thành (`24001698`)

**Cây chuẩn 6 loài:**
```text
(((((Homo_sap, Pan_tro),
  Gor_gor), Pon_abe),
  Mac_mul), Bos_tau)
```
**Outgroup:** `Bos_tau` (*Bos taurus*)
"""
    )
    st.markdown("---")
    st.info(
        "Web chạy trực tiếp toàn bộ mã nguồn Python `src/` (NJ, FM vét cạn, Hybrid WLS/NNLS, Bootstrap, Benchmark)."
    )


# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------

st.title("PhyloBench – So sánh Neighbor-Joining, Fitch-Margoliash & Hybrid")
st.markdown(
    "Ứng dụng web tương tác chạy trực tiếp pipeline **M1 → M10** xây dựng cây phát sinh chủng loại từ trình tự DNA thực tế (không giả định đồng hồ phân tử)."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🧬 1. Dữ liệu & Ma trận (M1–M3)",
        "🌳 2. Dựng & So sánh cây (M4–M7)",
        "📊 3. Tổng hợp, Bootstrap & Hiệu năng (M8–M10)",
        "🧪 4. Phòng thí nghiệm sống (Nhập dữ liệu mới)",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: Data & Distance Matrices (M1 - M3)
# ---------------------------------------------------------------------------

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số gen nghiên cứu", "4 gen", "3 ty thể + 1 nhân")
    c2.metric("Số loài", "6 loài", "5 linh trưởng + Bos_tau")
    c3.metric("Tổng trình tự DNA", "24 trình tự", "NCBI GenBank")
    c4.metric("Tổ hợp ma trận M3", "24 ma trận", "4 × 3 mô hình × 2 gap")

    st.subheader("Thống kê gióng hàng đa trình tự MSA (MUSCLE 5.3 – M2)")
    st.dataframe(load_msa_summary(), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Khám phá Ma trận khoảng cách tiến hóa (M3)")
    col_g, col_m, col_gap = st.columns(3)
    t1_gene = col_g.selectbox("Chọn gen", GENES, index=2, key="t1_gene")
    t1_model = col_m.selectbox(
        "Mô hình tiến hóa",
        MODELS,
        index=2,
        format_func=lambda k: MODEL_LABELS[k],
        key="t1_model",
    )
    t1_gap = col_gap.selectbox(
        "Chế độ xử lý gap/N",
        GAP_MODES,
        index=1,
        format_func=lambda k: GAP_LABELS[k],
        key="t1_gap",
    )

    dm_t1 = get_dm(t1_gene, t1_model, t1_gap)
    df_dm = dm_to_dataframe(dm_t1)

    left, right = st.columns([1.05, 1.0])
    with left:
        st.markdown("**Ma trận khoảng cách $6 \\times 6$**")
        st.dataframe(df_dm.style.format("{:.5f}"), width="stretch")
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Tải bảng CSV",
            df_dm.to_csv().encode("utf-8"),
            file_name=f"{t1_gene}_{t1_model}_{t1_gap}.csv",
            mime="text/csv",
            width="stretch",
        )
        dl2.download_button(
            "Tải định dạng PHYLIP (.phy)",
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
# TAB 2: Tree Reconstruction & Comparison (M4 - M7)
# ---------------------------------------------------------------------------

with tab2:
    st.subheader("Đối chiếu trực tiếp NJ (M4) ↔ Hybrid (M6) ↔ FM vét cạn (M5)")
    c_g, c_m, c_gap, c_style = st.columns([1, 1.2, 1.1, 1.1])
    t2_gene = c_g.selectbox("Chọn gen", GENES, index=3, key="t2_gene")
    t2_model = c_m.selectbox(
        "Mô hình",
        MODELS,
        index=2,
        format_func=lambda k: MODEL_LABELS[k],
        key="t2_model",
    )
    t2_gap = c_gap.selectbox(
        "Chế độ gap",
        GAP_MODES,
        index=1,
        format_func=lambda k: GAP_LABELS[k],
        key="t2_gap",
    )
    tree_view = c_style.selectbox(
        "Kiểu vẽ cây (M7)",
        ("Định gốc theo Bos_tau", "Không gốc (Equal-Angle)"),
        key="t2_view",
    )
    show_lens = st.checkbox("Hiển thị nhãn độ dài nhánh trên cây", value=True, key="t2_lens")

    bundle = get_gene_comparison(t2_gene, t2_model, t2_gap)
    cw, cn = bundle["wls"], bundle["nnls"]
    nj_r = cw["nj"]
    hw_r = cw["hybrid"]
    hn_r = cn["hybrid"]
    fw_r = cw["fm"]
    fn_r = cn["fm"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RF(NJ / Hybrid, chuẩn)", f"{cw['rf_hybrid_vs_ref']}/6", "Khớp chuẩn" if cw["rf_hybrid_vs_ref"] == 0 else "Lệch 1 nhánh")
    k2.metric("RF(FM-WLS, chuẩn)", f"{cw['rf_fm_vs_ref']}/6", "Trùng NJ" if cw["same_topology_as_fm"] else "Khác khung NJ")
    k3.metric("E_FM: NJ → Hybrid-WLS", f"{hw_r.e_fm:.5f}", f"-{cw['efm_reduction_pct']:.1f}% so với NJ", delta_color="inverse")
    k4.metric("E_FM tốt nhất (FM-WLS)", f"{fw_r.e_fm:.5f}", f"Nhánh âm NNLS: {hn_r.n_negative_branches}")

    df_cmp = pd.DataFrame(
        [
            {
                "Phương pháp": "NJ (M4)",
                "RF vs chuẩn": f"{cw['rf_nj_ref'] if 'rf_nj_ref' in cw else cw['rf_nj_vs_ref']}/6",
                "E_FM": nj_r.e_fm,
                "%SD": nj_r.percent_sd,
                "%SD_PHYLIP": nj_r.percent_sd_phylip,
                "Nhánh âm": nj_r.n_negative_branches,
                "Thời gian (ms)": nj_r.runtime_ms,
                "Newick": nj_r.newick,
            },
            {
                "Phương pháp": "Hybrid-WLS (M6)",
                "RF vs chuẩn": f"{cw['rf_hybrid_vs_ref']}/6",
                "E_FM": hw_r.e_fm,
                "%SD": hw_r.percent_sd,
                "%SD_PHYLIP": hw_r.percent_sd_phylip,
                "Nhánh âm": hw_r.n_negative_branches,
                "Thời gian (ms)": hw_r.runtime_ms,
                "Newick": hw_r.newick,
            },
            {
                "Phương pháp": "Hybrid-NNLS (M6)",
                "RF vs chuẩn": f"{cn['rf_hybrid_vs_ref']}/6",
                "E_FM": hn_r.e_fm,
                "%SD": hn_r.percent_sd,
                "%SD_PHYLIP": hn_r.percent_sd_phylip,
                "Nhánh âm": hn_r.n_negative_branches,
                "Thời gian (ms)": hn_r.runtime_ms,
                "Newick": hn_r.newick,
            },
            {
                "Phương pháp": "FM-WLS vét cạn (M5)",
                "RF vs chuẩn": f"{cw['rf_fm_vs_ref']}/6",
                "E_FM": fw_r.e_fm,
                "%SD": fw_r.percent_sd,
                "%SD_PHYLIP": fw_r.percent_sd_phylip,
                "Nhánh âm": fw_r.n_negative_branches,
                "Thời gian (ms)": fw_r.runtime_ms,
                "Newick": fw_r.newick,
            },
            {
                "Phương pháp": "FM-NNLS vét cạn (M5)",
                "RF vs chuẩn": f"{cn['rf_fm_vs_ref']}/6",
                "E_FM": fn_r.e_fm,
                "%SD": fn_r.percent_sd,
                "%SD_PHYLIP": fn_r.percent_sd_phylip,
                "Nhánh âm": fn_r.n_negative_branches,
                "Thời gian (ms)": fn_r.runtime_ms,
                "Newick": fn_r.newick,
            },
        ]
    )
    st.dataframe(
        df_cmp.drop(columns=["Newick"]).style.format(
            {"E_FM": "{:.6f}", "%SD": "{:.2f}%", "%SD_PHYLIP": "{:.2f}%", "Thời gian (ms)": "{:.3f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    is_rooted = tree_view.startswith("Định gốc")
    method_options = {
        "NJ (M4)": nj_r,
        "Hybrid-WLS (M6)": hw_r,
        "Hybrid-NNLS (M6)": hn_r,
        "FM-WLS vét cạn (M5)": fw_r,
        "FM-NNLS vét cạn (M5)": fn_r,
    }
    p_left, p_right = st.columns(2)
    with p_left:
        m_left = st.selectbox("Cây bên trái", list(method_options.keys()), index=0, key="m_left")
        r_left = method_options[m_left]
        rf_l = robinson_foulds(r_left, REF_TREE_6)["rf"]
        fig_l = render_tree_figure(
            r_left.newick,
            f"{t2_gene} – {m_left} | RF={rf_l}/6 | E_FM={r_left.e_fm:.5f}",
            rooted=is_rooted,
            show_branch_lengths=show_lens,
        )
        st.pyplot(fig_l)
        plt.close(fig_l)
    with p_right:
        m_right = st.selectbox("Cây bên phải", list(method_options.keys()), index=2, key="m_right")
        r_right = method_options[m_right]
        rf_r = robinson_foulds(r_right, REF_TREE_6)["rf"]
        fig_r = render_tree_figure(
            r_right.newick,
            f"{t2_gene} – {m_right} | RF={rf_r}/6 | E_FM={r_right.e_fm:.5f}",
            rooted=is_rooted,
            show_branch_lengths=show_lens,
        )
        st.pyplot(fig_r)
        plt.close(fig_r)

    with st.expander("Xem Top 10 cây Fitch-Margoliash (trong 105 cây) & Nhật ký từng vòng NJ"):
        top_rows = []
        best_e = cw["fm_top"][0].e_fm
        for rank, tr in enumerate(cw["fm_top"], 1):
            rf_val = robinson_foulds(tr, REF_TREE_6)["rf"]
            top_rows.append(
                {
                    "Hạng": rank,
                    "E_FM": tr.e_fm,
                    "ΔE_FM": tr.e_fm - best_e,
                    "%SD": tr.percent_sd,
                    "RF vs chuẩn": f"{rf_val}/6",
                    "Nhánh âm": tr.n_negative_branches,
                    "Newick": tr.newick,
                }
            )
        st.markdown(f"**Top 10 cây FM-WLS ({t2_gene} | {t2_model} | {t2_gap})**")
        st.dataframe(
            pd.DataFrame(top_rows).style.format({"E_FM": "{:.6f}", "ΔE_FM": "{:+.6f}", "%SD": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )
        st.markdown("**Nhật ký từng vòng tính ma trận $Q$ của NJ (M4)**")
        st.code(format_logs(nj_r, digits=4), language="text")


# ---------------------------------------------------------------------------
# TAB 3: Full Summary, Bootstrap, Bio.Phylo & Scaling Benchmark (M8 - M10)
# ---------------------------------------------------------------------------

with tab3:
    st.subheader("1. Bảng tổng hợp 24 tổ hợp thực nghiệm (4 gen × 3 mô hình × 2 gap)")
    if st.button("Chạy / Hiện bảng tổng hợp 24 ma trận thật", type="primary", key="btn_24"):
        st.session_state["show_24"] = True
    if st.session_state.get("show_24", False):
        exp_all = get_all_24_experiment()
        table_24 = pd.DataFrame(
            [
                {
                    "Gen": r["gene"],
                    "Mô hình": r["model"],
                    "Gap": r["gap_mode"],
                    "RF(NJ)": f"{r['rf_nj_ref']}/6",
                    "RF(FM)": f"{r['rf_fm_wls_ref']}/6",
                    "Trùng FM": "Có" if r["same_topology_hyb_fm"] else "Không",
                    "E_FM (NJ)": r["nj"].e_fm,
                    "E_FM (Hybrid-WLS)": r["hybrid_wls"].e_fm,
                    "E_FM (Hybrid-NNLS)": r["hybrid_nnls"].e_fm,
                    "E_FM (FM-WLS)": r["fm_wls"].e_fm,
                    "Giảm E_FM (%)": r["efm_reduction_pct"],
                }
                for r in exp_all["records"]
            ]
        )
        st.dataframe(
            table_24.style.format(
                {
                    "E_FM (NJ)": "{:.5f}",
                    "E_FM (Hybrid-WLS)": "{:.5f}",
                    "E_FM (Hybrid-NNLS)": "{:.5f}",
                    "E_FM (FM-WLS)": "{:.5f}",
                    "Giảm E_FM (%)": "{:.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("Bấm nút trên để chạy tổng hợp toàn bộ 24 tổ hợp (chạy 1 lần và tự lưu cache ~6–8 giây).")

    st.markdown("---")
    st.subheader("2. Chạy Bootstrap trực tiếp (M8)")
    bc1, bc2, bc3, bc4 = st.columns(4)
    b_gene = bc1.selectbox("Gen", GENES, index=2, key="b_gene")
    b_method = bc2.selectbox("Thuật toán", ("NJ (M4)", "Hybrid-NNLS (M6)", "FM-WLS (M5)"), key="b_method")
    b_reps = bc3.slider("Số lần lặp Bootstrap (B)", min_value=50, max_value=300, value=100, step=50, key="b_reps")
    b_gap = bc4.selectbox("Chế độ gap", GAP_MODES, index=1, format_func=lambda k: GAP_LABELS[k], key="b_gap")

    if st.button("Chạy Bootstrap ngay", type="primary", key="run_boot_btn"):
        msa_b = read_msa(MSA_DIR / f"{b_gene}.fasta", gene=b_gene)
        if b_method.startswith("NJ"):
            tree_fn = run_nj
        elif b_method.startswith("Hybrid"):
            tree_fn = lambda d: run_hybrid(d, non_negative=True)
        else:
            tree_fn = lambda d: run_fm(d, non_negative=False, top_k=1)[0]

        with st.spinner(f"Đang chạy Bootstrap {b_reps} lần trên {b_gene} ({b_method})..."):
            boot = run_bootstrap(msa_b, tree_fn, model="k2p", gap_mode=b_gap, n_replicates=b_reps, seed=42)

        m1, m2, m3 = st.columns(3)
        m1.metric("Thành công", f"{boot['n_success']}/{boot['n_replicates']}")
        m2.metric("Hỗ trợ (Homo_sap, Pan_tro)", f"{boot['target_support'].get('Homo_Pan', 0.0):.1f}%")
        m3.metric("Hỗ trợ ((Homo, Pan), Gor)", f"{boot['target_support'].get('Homo_Pan_Gorilla', 0.0):.1f}%")

        bp_rows = [
            {"Phân hoạch (Bipartition)": format_bipartition(bp), "Tỷ lệ hỗ trợ (%)": pct}
            for bp, pct in sorted(boot["bipartition_support"].items(), key=lambda kv: -kv[1])[:8]
        ]
        st.dataframe(pd.DataFrame(bp_rows).style.format({"Tỷ lệ hỗ trợ (%)": "{:.1f}%"}), width="stretch", hide_index=True)

    st.markdown("---")
    col_bio, col_bench = st.columns([1.0, 1.35])
    with col_bio:
        st.subheader("3. Đối chiếu Bio.Phylo (M9)")
        st.dataframe(get_biopython_check("k2p", "pairwise"), width="stretch", hide_index=True)
        st.caption("NJ tự cài đặt (M4) trùng khớp 100% với Bio.Phylo (RF = 0, sai lệch nhánh ~10⁻⁹).")

    with col_bench:
        st.subheader("4. Benchmark Thời gian & RAM theo n (M10)")
        if st.button("Chạy benchmark n = 4..10 (M10)", key="btn_bench"):
            st.session_state["show_bench"] = True
        if st.session_state.get("show_bench", False):
            bench_rows = get_scaling_benchmark()
            by_nm = {(r["n_taxa"], r["method"]): r for r in bench_rows}
            sizes = (4, 5, 6, 7, 8, 10)
            fig_b, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=130)
            styles = {
                "nj": ("NJ", "o-", "#1e40af"),
                "hybrid_wls": ("Hybrid-WLS", "s-", "#0284c7"),
                "hybrid_nnls": ("Hybrid-NNLS", "^--", "#0d9488"),
                "fm_wls": ("FM-WLS", "D-", "#d97706"),
                "fm_nnls": ("FM-NNLS", "v--", "#dc2626"),
            }
            for mk, (lbl, fmt, col) in styles.items():
                xs = [n for n in sizes if not by_nm[(n, mk)]["skipped"]]
                ax1.semilogy(xs, [by_nm[(n, mk)]["runtime_ms"] for n in xs], fmt, color=col, lw=1.8, label=lbl)
                ax2.plot(xs, [by_nm[(n, mk)]["peak_ram_kb"] for n in xs], fmt, color=col, lw=1.8, label=lbl)
            for ax, yl, tt in ((ax1, "Thời gian (ms, log)", "Thời gian chạy"), (ax2, "RAM đỉnh (KB)", "RAM đỉnh tracemalloc")):
                ax.axvline(7.5, color="#94a3b8", linestyle=":", lw=1.3)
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
        else:
            st.caption("Bấm nút trên để đo thời gian & RAM đỉnh trực tiếp trên server cho n = 4, 5, 6, 7, 8, 10.")


# ---------------------------------------------------------------------------
# TAB 4: Live Interactive Lab (Custom Matrix OR Custom FASTA Upload)
# ---------------------------------------------------------------------------

with tab4:
    st.subheader("Chạy thử NJ, Hybrid & FM trên dữ liệu tự nhập")
    lab_mode = st.radio(
        "Chọn kiểu dữ liệu đầu vào",
        ("Nhập / sửa ma trận khoảng cách n × n", "Tải lên file MSA (.fasta) đã gióng hàng"),
        horizontal=True,
    )

    if lab_mode.startswith("Nhập"):
        p1, p2, p3 = st.columns(3)
        if "custom_df" not in st.session_state:
            st.session_state["custom_df"] = pd.DataFrame(
                [[0.0, 6.0, 4.0, 9.0], [6.0, 0.0, 8.0, 15.0], [4.0, 8.0, 0.0, 7.0], [9.0, 15.0, 7.0, 0.0]],
                index=["A", "B", "C", "D"],
                columns=["A", "B", "C", "D"],
            )
        if p1.button("Nạp Ví dụ 4 loài (Mục 4)", width="stretch"):
            st.session_state["custom_df"] = pd.DataFrame(
                [[0.0, 6.0, 4.0, 9.0], [6.0, 0.0, 8.0, 15.0], [4.0, 8.0, 0.0, 7.0], [9.0, 15.0, 7.0, 0.0]],
                index=["A", "B", "C", "D"],
                columns=["A", "B", "C", "D"],
            )
        if p2.button("Nạp Ca biên nhánh âm (4 loài)", width="stretch"):
            st.session_state["custom_df"] = pd.DataFrame(
                [[0.0, 7.0, 7.0, 1.0], [7.0, 0.0, 2.0, 12.0], [7.0, 2.0, 0.0, 11.0], [1.0, 12.0, 11.0, 0.0]],
                index=["A", "B", "C", "D"],
                columns=["A", "B", "C", "D"],
            )
        if p3.button("Nạp Mô phỏng 8 loài (Hybrid)", width="stretch"):
            dm8 = make_synthetic_dm(8, noise=0.04, seed=88)
            st.session_state["custom_df"] = dm_to_dataframe(dm8).round(4)

        st.caption("Bạn có thể bấm trực tiếp vào bất kỳ ô nào bên dưới để thay đổi số (ma trận sẽ tự đối xứng hóa theo nửa trên).")
        edited_df = st.data_editor(st.session_state["custom_df"], width="stretch")

        if st.button("Chạy NJ + Hybrid + FM trên ma trận này", type="primary"):
            try:
                labels = [str(x) for x in edited_df.columns]
                arr = edited_df.to_numpy(dtype=float)
                n = len(labels)
                # Tu doi xung hoa nua tren va dat duong cheo = 0 de nguoi dung sua nhanh
                sym = np.zeros((n, n), dtype=float)
                for i in range(n):
                    for j in range(i + 1, n):
                        val = float(arr[i, j])
                        if not math.isfinite(val) or val < 0:
                            raise ValueError(f"Khoảng cách ({labels[i]}, {labels[j]}) không hợp lệ: {val}")
                        sym[i, j] = sym[j, i] = val

                dm_custom = DistanceMatrix(labels=labels, matrix=sym.tolist(), model="p", gap_mode="complete", gene="custom")
                c_w = compare_nj_hybrid_fm(dm_custom, non_negative=False, max_fm_taxa=7, reference_tree=None)
                c_n = compare_nj_hybrid_fm(dm_custom, non_negative=True, max_fm_taxa=7, reference_tree=None)

                out_rows = [
                    ("NJ (M4)", c_w["nj"]),
                    ("Hybrid-WLS (M6)", c_w["hybrid"]),
                    ("Hybrid-NNLS (M6)", c_n["hybrid"]),
                ]
                if c_w["fm"] is not None:
                    out_rows.append(("FM-WLS vét cạn (M5)", c_w["fm"]))
                    out_rows.append(("FM-NNLS vét cạn (M5)", c_n["fm"]))
                else:
                    st.info(f"Với n = {n} ≥ 8 loài, FM vét cạn tự động bỏ qua và dùng Hybrid thay thế.")

                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Phương pháp": name,
                                "E_FM": r.e_fm,
                                "%SD": r.percent_sd,
                                "Nhánh âm": r.n_negative_branches,
                                "Thời gian (ms)": r.runtime_ms,
                                "Newick": r.newick,
                            }
                            for name, r in out_rows
                        ]
                    ).style.format({"E_FM": "{:.6f}", "%SD": "{:.2f}%", "Thời gian (ms)": "{:.3f}"}),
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
                    )
                    st.pyplot(fig1)
                    plt.close(fig1)
                with f2:
                    fig2 = render_tree_figure(
                        c_n["hybrid"].newick,
                        f"Hybrid-NNLS (M6) | E_FM={c_n['hybrid'].e_fm:.5f} | Nhánh âm={c_n['hybrid'].n_negative_branches}",
                        rooted=True,
                        outgroup=labels[-1],
                    )
                    st.pyplot(fig2)
                    plt.close(fig2)
            except Exception as exc:
                st.error(f"Lỗi đầu vào: {exc}")

    else:
        uploaded = st.file_uploader("Chọn file MSA (.fasta / .fa) đã gióng hàng cùng độ dài", type=["fasta", "fa", "aln"])
        uc1, uc2 = st.columns(2)
        u_model = uc1.selectbox("Mô hình", MODELS, index=2, format_func=lambda k: MODEL_LABELS[k], key="u_model")
        u_gap = uc2.selectbox("Chế độ gap", GAP_MODES, index=1, format_func=lambda k: GAP_LABELS[k], key="u_gap")

        if uploaded is not None and st.button("Phân tích file FASTA", type="primary"):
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
                c_w = compare_nj_hybrid_fm(dm_u, non_negative=False, max_fm_taxa=7, reference_tree=None)
                c_n = compare_nj_hybrid_fm(dm_u, non_negative=True, max_fm_taxa=7, reference_tree=None)

                st.success(f"Đọc thành công {msa_u.n_taxa} loài × {msa_u.length} bp!")
                st.dataframe(dm_to_dataframe(dm_u).style.format("{:.5f}"), width="stretch")

                fig_u = render_tree_figure(
                    c_n["hybrid"].newick,
                    f"Cây Hybrid-NNLS ({uploaded.name} | {u_model} | {u_gap}) | E_FM={c_n['hybrid'].e_fm:.5f}",
                    rooted=True,
                    outgroup=msa_u.labels[-1],
                )
                st.pyplot(fig_u)
                plt.close(fig_u)
                st.download_button(
                    "Tải chuỗi Newick (Hybrid-NNLS)",
                    c_n["hybrid"].newick.encode("utf-8"),
                    file_name=f"{Path(uploaded.name).stem}_hybrid_nnls.nwk",
                )
            except Exception as exc:
                st.error(f"Không thể xử lý file FASTA: {exc}")
