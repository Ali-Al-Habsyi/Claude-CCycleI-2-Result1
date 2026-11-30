"""Metrics, statistics and the parameter audit."""
from .metrics import (
    bootstrap_ci,
    effective_rank,
    nmse,
    paired_bootstrap_diff,
    participation_ratio,
    pearson,
    principal_angles,
    r2,
    spearman,
    spectral_norm,
    summarize,
)
from .param_audit import audit, summarize_audit

__all__ = ["nmse", "r2", "bootstrap_ci", "paired_bootstrap_diff", "spearman", "pearson", "effective_rank",
           "participation_ratio", "spectral_norm", "principal_angles", "summarize", "audit", "summarize_audit"]
