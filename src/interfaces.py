"""Data contracts (interfaces) dung chung cho toan bo pipeline M2 -> M10."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MSA:
    """Tap trinh tu da giong hang (Multiple Sequence Alignment)."""

    gene: str
    labels: list[str]
    sequences: list[str]

    @property
    def n_taxa(self) -> int:
        return len(self.labels)

    @property
    def length(self) -> int:
        return len(self.sequences[0]) if self.sequences else 0


@dataclass(frozen=True)
class DistanceMatrix:
    """Ma tran khoang cach doi xung n x n giua cac loai."""

    labels: list[str]
    matrix: list[list[float]]
    model: str  # "p", "jc69", "k2p"
    gap_mode: str  # "complete", "pairwise"
    gene: str = ""

    @property
    def n_taxa(self) -> int:
        return len(self.labels)


@dataclass
class TreeResult:
    """Ket qua chuan cua moi thuat toan dung cay (NJ, FM, Hybrid)."""

    method: str  # "nj", "fm", "fm_nnls", "hybrid", "hybrid_nnls"
    newick: str
    edges: list[tuple[str, str, float]] = field(default_factory=list)
    e_fm: float | None = None
    percent_sd: float | None = None
    percent_sd_phylip: float | None = None
    n_negative_branches: int = 0
    runtime_ms: float = 0.0
    logs: list[dict[str, Any]] = field(default_factory=list)
