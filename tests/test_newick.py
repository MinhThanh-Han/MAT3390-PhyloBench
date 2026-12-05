"""Unit tests cho module M7 (`src/newick.py`)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

if "--show" in sys.argv:
    matplotlib.use("TkAgg")
else:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from src.newick import (
    TreeNode,
    extract_bipartitions,
    pairwise_distances,
    parse_newick,
    plot_rooted_tree,
    plot_unrooted_tree,
    root_tree_by_outgroup,
    to_newick,
)

REF_6_NEWICK = "(((((Homo_sap, Pan_tro), Gor_gor), Pon_abe), Mac_mul), Bos_tau)"
NJ_4_NEWICK = "(A:0.5,B:5.5,(C:0.5,D:6.5):2.5);"
FM_4_NEWICK = "(A:0.7927,B:5.2073,(C:0.7487,D:6.2513):2.3756);"


class TestParseAndSerializeNewick:
    def test_parse_4_taxon_nj_with_branch_lengths(self) -> None:
        tree = parse_newick(NJ_4_NEWICK)
        assert sorted(tree.leaves()) == ["A", "B", "C", "D"]
        assert len(tree.children) == 3  # unrooted star-like root (u connected to A, B, v)

        dists = pairwise_distances(tree)
        assert math.isclose(dists[("A", "B")], 6.0)
        assert math.isclose(dists[("A", "C")], 3.5)
        assert math.isclose(dists[("B", "D")], 14.5)
        assert math.isclose(dists[("C", "D")], 7.0)

    def test_parse_6_taxon_reference_without_branch_lengths(self) -> None:
        tree = parse_newick(REF_6_NEWICK)
        assert tree.leaves() == [
            "Homo_sap",
            "Pan_tro",
            "Gor_gor",
            "Pon_abe",
            "Mac_mul",
            "Bos_tau",
        ]
        assert len(tree.children) == 2
        assert tree.children[1].name == "Bos_tau"
        assert tree.children[1].branch_length is None

    def test_parse_supports_negative_scientific_and_internal_labels(self) -> None:
        nwk = "((Homo_sap:1.5e-2,Pan_tro:-0.01)95:0.04,Gor_gor:0.08);"
        tree = parse_newick(nwk)
        clade = tree.children[0]
        assert clade.name == "95"
        assert math.isclose(clade.branch_length or 0.0, 0.04)
        assert math.isclose(clade.children[0].branch_length or 0.0, 0.015)
        assert math.isclose(clade.children[1].branch_length or 0.0, -0.01)

    def test_parse_supports_quoted_labels(self) -> None:
        tree = parse_newick("('Homo sapiens':0.1,'Pan troglodytes':0.2);")
        assert tree.leaves() == ["Homo sapiens", "Pan troglodytes"]

    def test_roundtrip_serialize_and_reparse(self) -> None:
        original = parse_newick(FM_4_NEWICK)
        serialized = to_newick(original)
        assert serialized.endswith(";")
        reparsed = parse_newick(serialized)

        assert sorted(reparsed.leaves()) == sorted(original.leaves())
        d_orig = pairwise_distances(original)
        d_re = pairwise_distances(reparsed)
        for pair, val in d_orig.items():
            assert math.isclose(d_re[pair], val, rel_tol=1e-9, abs_tol=1e-9)

    def test_serialize_reference_without_branch_lengths(self) -> None:
        tree = parse_newick(REF_6_NEWICK)
        assert to_newick(tree) == "(((((Homo_sap,Pan_tro),Gor_gor),Pon_abe),Mac_mul),Bos_tau);"

    @pytest.mark.parametrize(
        "bad_newick",
        [
            "",
            "   ;",
            "(A,B",
            "(A,B));",
            "();",
            "(A:,B:1);",
            "(A:abc,B:1);",
            "(A,B);extra_after",
        ],
    )
    def test_parse_invalid_newick_raises_value_error(self, bad_newick: str) -> None:
        with pytest.raises(ValueError):
            parse_newick(bad_newick)


class TestOutgroupRooting:
    def test_root_unrooted_6_taxon_by_bos_tau_preserves_distances(self) -> None:
        unrooted_nwk = (
            "(Bos_tau:0.40,Mac_mul:0.20,"
            "(((Homo_sap:0.05,Pan_tro:0.06):0.04,Gor_gor:0.08):0.07,Pon_abe:0.12):0.15);"
        )
        unrooted = parse_newick(unrooted_nwk)
        rooted = root_tree_by_outgroup(unrooted, outgroup="Bos_tau")

        assert len(rooted.children) == 2
        child_names = {c.name for c in rooted.children}
        assert "Bos_tau" in child_names

        out_child = next(c for c in rooted.children if c.name == "Bos_tau")
        in_child = next(c for c in rooted.children if c.name != "Bos_tau")
        assert math.isclose(out_child.branch_length or 0.0, 0.20)
        assert math.isclose(in_child.branch_length or 0.0, 0.20)

        d_before = pairwise_distances(unrooted)
        d_after = pairwise_distances(rooted)
        for pair, val in d_before.items():
            assert math.isclose(d_after[pair], val, rel_tol=1e-9, abs_tol=1e-9)

        assert extract_bipartitions(rooted) == extract_bipartitions(unrooted)

    def test_reroot_already_rooted_tree_from_ingroup_to_bos_tau(self) -> None:
        wrongly_rooted = parse_newick(
            "((Homo_sap:0.05,Pan_tro:0.06):0.10,"
            "(Gor_gor:0.08,(Pon_abe:0.12,(Mac_mul:0.20,Bos_tau:0.40):0.15):0.07):0.04);"
        )
        rerooted = root_tree_by_outgroup(wrongly_rooted, outgroup="Bos_tau")

        d_before = pairwise_distances(wrongly_rooted)
        d_after = pairwise_distances(rerooted)
        for pair, val in d_before.items():
            assert math.isclose(d_after[pair], val, rel_tol=1e-9, abs_tol=1e-9)

        assert extract_bipartitions(rerooted) == extract_bipartitions(parse_newick(REF_6_NEWICK))

    def test_root_reference_6_taxon_without_branch_lengths(self) -> None:
        tree = parse_newick(REF_6_NEWICK)
        rooted = root_tree_by_outgroup(tree, outgroup="Bos_tau")
        assert len(rooted.children) == 2
        assert any(c.name == "Bos_tau" and c.is_leaf for c in rooted.children)
        assert extract_bipartitions(rooted) == extract_bipartitions(tree)

    def test_root_4_taxon_pipeline_example_by_outgroup_d(self) -> None:
        tree = parse_newick(NJ_4_NEWICK)
        rooted = root_tree_by_outgroup(tree, outgroup="D")
        d_before = pairwise_distances(tree)
        d_after = pairwise_distances(rooted)
        for pair, val in d_before.items():
            assert math.isclose(d_after[pair], val, rel_tol=1e-9, abs_tol=1e-9)

    def test_root_missing_outgroup_raises_value_error(self) -> None:
        tree = parse_newick(NJ_4_NEWICK)
        with pytest.raises(ValueError, match="Bos_tau"):
            root_tree_by_outgroup(tree, outgroup="Bos_tau")


class TestBipartitions:
    def test_4_taxon_pipeline_nontrivial_bipartition(self) -> None:
        nj_tree = parse_newick(NJ_4_NEWICK)
        fm_tree = parse_newick(FM_4_NEWICK)
        rooted_tree = parse_newick("((A,B),(C,D));")

        expected = {frozenset({frozenset({"A", "B"}), frozenset({"C", "D"})})}
        assert extract_bipartitions(nj_tree) == expected
        assert extract_bipartitions(fm_tree) == expected
        assert extract_bipartitions(rooted_tree) == expected

    def test_6_taxon_reference_has_3_nontrivial_bipartitions(self) -> None:
        ref = parse_newick(REF_6_NEWICK)
        splits = extract_bipartitions(ref)
        assert len(splits) == 3  # n - 3 = 6 - 3 = 3

        expected = {
            frozenset(
                {
                    frozenset({"Homo_sap", "Pan_tro"}),
                    frozenset({"Gor_gor", "Pon_abe", "Mac_mul", "Bos_tau"}),
                }
            ),
            frozenset(
                {
                    frozenset({"Homo_sap", "Pan_tro", "Gor_gor"}),
                    frozenset({"Pon_abe", "Mac_mul", "Bos_tau"}),
                }
            ),
            frozenset(
                {
                    frozenset({"Mac_mul", "Bos_tau"}),
                    frozenset({"Homo_sap", "Pan_tro", "Gor_gor", "Pon_abe"}),
                }
            ),
        }
        assert splits == expected

    def test_bipartitions_include_trivial_counts(self) -> None:
        ref = parse_newick(REF_6_NEWICK)
        all_splits = extract_bipartitions(ref, include_trivial=True)
        assert len(all_splits) == 9  # 2n - 3 = 9 for n=6

    def test_bipartitions_symmetric_difference_for_rf(self) -> None:
        ref = parse_newick(REF_6_NEWICK)
        swapped = parse_newick(
            "(((((Homo_sap, Pan_tro), Pon_abe), Gor_gor), Mac_mul), Bos_tau);"
        )
        rf = len(extract_bipartitions(ref) ^ extract_bipartitions(swapped))
        assert rf == 2


class TestMatplotlibPlotting:
    def test_plot_rooted_and_unrooted_4_taxon_pipeline_trees(self, tmp_path: Path) -> None:
        nj_tree = parse_newick(NJ_4_NEWICK)
        rooted_nj = root_tree_by_outgroup(nj_tree, outgroup="D")

        unrooted_png = tmp_path / "nj_4_unrooted.png"
        fig_u, ax_u = plot_unrooted_tree(
            nj_tree, title="4-taxon NJ (Unrooted)", save_path=unrooted_png
        )
        texts_u = {t.get_text() for t in ax_u.texts}
        assert {"A", "B", "C", "D"}.issubset(texts_u)
        assert unrooted_png.exists() and unrooted_png.stat().st_size > 0
        plt.close(fig_u)

        rooted_png = tmp_path / "nj_4_rooted.png"
        fig_r, ax_r = plot_rooted_tree(
            rooted_nj, title="4-taxon NJ (Rooted D)", outgroup="D", save_path=rooted_png
        )
        texts_r = {t.get_text() for t in ax_r.texts}
        assert {"A", "B", "C", "D"}.issubset(texts_r)
        assert rooted_png.exists() and rooted_png.stat().st_size > 0
        plt.close(fig_r)

    def test_plot_rooted_and_unrooted_6_taxon_reference(self, tmp_path: Path) -> None:
        ref = parse_newick(REF_6_NEWICK)
        rooted_ref = root_tree_by_outgroup(ref, outgroup="Bos_tau")

        unrooted_png = tmp_path / "ref_6_unrooted.png"
        fig_u, ax_u = plot_unrooted_tree(ref, title="Ref 6-taxon (Unrooted)", save_path=unrooted_png)
        texts_u = {t.get_text() for t in ax_u.texts}
        assert {
            "Homo_sap",
            "Pan_tro",
            "Gor_gor",
            "Pon_abe",
            "Mac_mul",
            "Bos_tau",
        }.issubset(texts_u)
        assert unrooted_png.exists() and unrooted_png.stat().st_size > 0
        plt.close(fig_u)

        rooted_png = tmp_path / "ref_6_rooted.png"
        fig_r, ax_r = plot_rooted_tree(
            rooted_ref,
            title="Ref 6-taxon (Rooted Bos_tau)",
            outgroup="Bos_tau",
            save_path=rooted_png,
        )
        texts_r = {t.get_text() for t in ax_r.texts}
        assert {
            "Homo_sap",
            "Pan_tro",
            "Gor_gor",
            "Pon_abe",
            "Mac_mul",
            "Bos_tau",
        }.issubset(texts_r)
        assert rooted_png.exists() and rooted_png.stat().st_size > 0
        plt.close(fig_r)


def _run_visual_demo(*, show: bool, save_dir: Path | None) -> None:
    """Ve cay mau (4 loai Muc 4 va 6 loai chuan) bang Matplotlib."""
    cases = [
        ("4_taxon_NJ", NJ_4_NEWICK, "D"),
        ("4_taxon_FM", FM_4_NEWICK, "D"),
        ("6_taxon_Ref", REF_6_NEWICK, "Bos_tau"),
    ]
    for label, nwk, out in cases:
        tree = parse_newick(nwk)
        rooted = root_tree_by_outgroup(tree, outgroup=out)
        fig, (ax_u, ax_r) = plt.subplots(1, 2, figsize=(14, 5.5))
        plot_unrooted_tree(tree, ax=ax_u, title=f"{label} (Unrooted)", outgroup=out)
        plot_rooted_tree(rooted, ax=ax_r, title=f"{label} (Rooted: {out})", outgroup=out)
        fig.tight_layout()
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            out_png = save_dir / f"{label}.png"
            fig.savefig(out_png, dpi=200, bbox_inches="tight")
            print(f"Saved: {out_png}")
    if show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    args, remaining = parser.parse_known_args()
    if args.show or args.save_dir is not None:
        _run_visual_demo(show=args.show, save_dir=args.save_dir)
    else:
        raise SystemExit(pytest.main([__file__, "-v", *remaining]))
