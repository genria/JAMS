# Copyright (c) 2026 JAMS Authors.
"""Shared selector data types and LightGBM surrogate helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from lightgbm import LGBMClassifier

from jams.data import NUM_CLASSES
from jams.transforms import NUM_TRANSFORMS, TRANSFORM_NAMES, TRANSFORM_TO_IDX

if TYPE_CHECKING:
    from jams.selectors import BaseSelector

MIN_S_BAR = 1e-6
MIN_CLASSES_FOR_FIT = 2


@dataclass(frozen=True)
class TestTriple:
    """Single metamorphic test triple referencing a pool position."""

    source_pos: int
    tau: str
    s_bar: float

    def dedup_key(self) -> tuple[int, str, float]:
        """Return discrete duplicate-detection key ``(source_pos, tau, round(s_bar, 2))``."""
        return (self.source_pos, self.tau, round(self.s_bar, 2))


@dataclass(frozen=True)
class SelectorContext:
    """Black-box pool information visible to selectors (never ground-truth labels)."""

    embeddings: np.ndarray
    median_dist: float
    knn_indices: np.ndarray
    source_preds: np.ndarray
    source_ugini: np.ndarray
    source_umargin: np.ndarray
    source_indices: np.ndarray

    @property
    def pool_size(self) -> int:
        """Return number of candidate source images in the pool."""
        return int(self.embeddings.shape[0])


@dataclass(frozen=True)
class BanditParams:
    """Hyperparameters for M6 neural contextual bandit."""

    epsilon: float = 0.1
    epochs: int = 10
    lr: float = 1e-3
    batch_size: int = 64


@dataclass(frozen=True)
class LgbmParams:
    """Hyperparameters for the LightGBM bootstrap surrogate ensemble."""

    ensemble_size: int = 5
    n_estimators: int = 50
    max_depth: int = 5
    num_leaves: int = 15
    lr: float = 0.1
    min_child_samples: int = 10
    subsample_for_bin: int = 2000


@dataclass(frozen=True)
class JamsParams:
    """Hyperparameters specific to JAMS / M7 acquisition and candidate generation."""

    b0: int = 100
    m_candidates: int = 4096
    k_cap: int = 3
    beta: float = 1.0
    alpha: float = 0.5
    sigma_pert: float = 0.1
    v_min: int = 10


@dataclass(frozen=True)
class SelectorHyperparams:
    """Grouped configuration hyperparameters for all selectors."""

    batch_size: int = 50
    m_div: int = 512
    m7_init_frac: float = 0.2
    m7_time_init: int = 200
    bandit: BanditParams = field(default_factory=BanditParams)
    lgbm: LgbmParams = field(default_factory=LgbmParams)
    jams: JamsParams = field(default_factory=JamsParams)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SelectorHyperparams:
        """Construct ``SelectorHyperparams`` from a flat YAML dictionary."""
        return cls(
            batch_size=int(raw.get("batch_size", 50)),
            m_div=int(raw.get("m_div", 512)),
            m7_init_frac=float(raw.get("m7_init_frac", 0.2)),
            m7_time_init=int(raw.get("m7_time_init", 200)),
            bandit=BanditParams(
                epsilon=float(raw.get("bandit_epsilon", 0.1)),
                epochs=int(raw.get("bandit_epochs", 10)),
                lr=float(raw.get("bandit_lr", 1e-3)),
                batch_size=int(raw.get("bandit_batch_size", 64)),
            ),
            lgbm=LgbmParams(
                ensemble_size=int(raw.get("ensemble_size", 5)),
                n_estimators=int(raw.get("lgbm_n_estimators", 50)),
                max_depth=int(raw.get("lgbm_max_depth", 5)),
                num_leaves=int(raw.get("lgbm_num_leaves", 15)),
                lr=float(raw.get("lgbm_lr", 0.1)),
                min_child_samples=int(raw.get("lgbm_min_child_samples", 10)),
                subsample_for_bin=int(raw.get("lgbm_subsample_for_bin", 2000)),
            ),
            jams=JamsParams(
                b0=int(raw.get("b0", 100)),
                m_candidates=int(raw.get("m_candidates", 4096)),
                k_cap=int(raw.get("k_cap", 3)),
                beta=float(raw.get("beta", 1.0)),
                alpha=float(raw.get("alpha", 0.5)),
                sigma_pert=float(raw.get("sigma_pert", 0.1)),
                v_min=int(raw.get("v_min", 10)),
            ),
        )


@dataclass(frozen=True)
class SelectorInit:
    """Common initialization arguments for all selectors."""

    name: str
    ctx: SelectorContext
    params: SelectorHyperparams
    seed: int
    budget: int | None = None


@dataclass(frozen=True)
class AcquisitionSpec:
    """Acquisition scoring parameters for LightGBM surrogate ensembles."""

    ctx: SelectorContext
    viol_counts: np.ndarray
    beta: float
    alpha: float
    include_ugini: bool = True


@dataclass(frozen=True)
class JamsVariantFlags:
    """Ablation switches for JAMS (M8, A1, A3, A4)."""

    alpha_override: float | None = None
    include_ugini: bool = True
    randomize_transform: bool = False


@dataclass
class SurrogateHistory:
    """Mutable history container shared by surrogate-based selectors."""

    obs_x: list[np.ndarray] = field(default_factory=list)
    obs_v: list[int] = field(default_factory=list)
    viol_triples: list[TestTriple] = field(default_factory=list)
    viol_counts: np.ndarray = field(
        default_factory=lambda: np.zeros((NUM_CLASSES, NUM_TRANSFORMS), dtype=np.int64)
    )
    used: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


def sample_s_bar(rng: np.random.Generator, low: float = 0.0, high: float = 1.0) -> float:
    """Sample normalized severity in ``(low, high]``."""
    val = float(rng.uniform(low, high))
    if low == 0.0 and val <= 0.0:
        return MIN_S_BAR
    return min(max(val, MIN_S_BAR), 1.0)


def encode_triples(
    triples: list[TestTriple],
    ctx: SelectorContext,
    *,
    include_ugini: bool = True,
) -> np.ndarray:
    """Encode triples into 49-d (or 48-d for A4) feature matrix ``z(q)``."""
    count = len(triples)
    emb_dim = int(ctx.embeddings.shape[1])
    total_dim = emb_dim + NUM_TRANSFORMS + 1 + NUM_CLASSES + (1 if include_ugini else 0)
    feats = np.zeros((count, total_dim), dtype=np.float32)

    positions = np.fromiter((t.source_pos for t in triples), dtype=np.int64, count=count)
    feats[:, :emb_dim] = ctx.embeddings[positions]

    s_offset = emb_dim + NUM_TRANSFORMS
    pred_offset = s_offset + 1
    preds = ctx.source_preds[positions]
    for row_i, triple in enumerate(triples):
        feats[row_i, emb_dim + TRANSFORM_TO_IDX[triple.tau]] = 1.0
        feats[row_i, s_offset] = triple.s_bar
        feats[row_i, pred_offset + int(preds[row_i])] = 1.0

    if include_ugini:
        feats[:, pred_offset + NUM_CLASSES] = ctx.source_ugini[positions]
    return feats


def fit_lgbm_ensemble(
    x_train: np.ndarray,
    y_train: np.ndarray,
    lgbm_cfg: LgbmParams,
    rng: np.random.Generator,
) -> list[LGBMClassifier]:
    """Fit an ``E``-model bootstrap LightGBM ensemble."""
    n_samples = int(x_train.shape[0])
    models_out: list[LGBMClassifier] = []
    for _ in range(lgbm_cfg.ensemble_size):
        boot_idx = rng.integers(0, n_samples, size=n_samples)
        y_boot = y_train[boot_idx]
        if np.unique(y_boot).size < MIN_CLASSES_FOR_FIT:
            x_fit, y_fit = x_train, y_train
        else:
            x_fit, y_fit = x_train[boot_idx], y_boot
        clf = LGBMClassifier(
            n_estimators=lgbm_cfg.n_estimators,
            max_depth=lgbm_cfg.max_depth,
            num_leaves=lgbm_cfg.num_leaves,
            learning_rate=lgbm_cfg.lr,
            min_child_samples=lgbm_cfg.min_child_samples,
            subsample_for_bin=lgbm_cfg.subsample_for_bin,
            verbose=-1,
            n_jobs=1,
            deterministic=True,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        clf.fit(x_fit, y_fit)
        models_out.append(clf)
    return models_out


def acquisition_scores(
    ensemble: list[LGBMClassifier],
    candidates: list[TestTriple],
    acq: AcquisitionSpec,
) -> np.ndarray:
    """Compute ``a(q) = (mu(q) + beta * sigma(q)) * (1 + n_{y_hat, tau})^(-alpha)``."""
    x_cand = encode_triples(candidates, acq.ctx, include_ugini=acq.include_ugini)
    preds = np.stack([clf.predict_proba(x_cand)[:, 1] for clf in ensemble], axis=0)
    mu = np.mean(preds, axis=0)
    sigma = np.std(preds, axis=0)
    novelty = np.fromiter(
        (
            (
                1.0
                + float(
                    acq.viol_counts[
                        int(acq.ctx.source_preds[t.source_pos]), TRANSFORM_TO_IDX[t.tau]
                    ]
                )
            )
            ** (-acq.alpha)
            for t in candidates
        ),
        dtype=np.float64,
        count=len(candidates),
    )
    return (mu + acq.beta * sigma) * novelty


def pick_top_with_cap(
    candidates: list[TestTriple],
    scores: np.ndarray,
    used_counts: np.ndarray,
    n_select: int,
    k_cap: int,
) -> tuple[list[TestTriple], int]:
    """Greedily pick top-``n_select`` candidates respecting per-source ``k_cap``."""
    order = np.argsort(-scores, kind="mergesort")
    chosen: list[TestTriple] = []
    chosen_idx: set[int] = set()
    batch_used = used_counts.copy()
    for idx in order:
        cand = candidates[int(idx)]
        if batch_used[cand.source_pos] < k_cap:
            chosen.append(cand)
            chosen_idx.add(int(idx))
            batch_used[cand.source_pos] += 1
            if len(chosen) == n_select:
                return chosen, 0

    relax_count = 0
    for idx in order:
        if int(idx) not in chosen_idx:
            relax_count += 1
            chosen.append(candidates[int(idx)])
            if len(chosen) == n_select:
                break
    return chosen, relax_count


def append_local_perturbations(
    selector: BaseSelector,
    hist: SurrogateHistory,
    candidates: list[TestTriple],
    local_seen: set[tuple[int, str, float]],
    counts: tuple[int, int],
) -> None:
    """Append severity and k-NN neighbor perturbations of prior violations."""
    n_sev, n_nbr = counts
    n_viols = len(hist.viol_triples)
    for _ in range(n_sev):
        parent = hist.viol_triples[int(selector.rng.integers(0, n_viols))]
        s_new = float(
            np.clip(
                parent.s_bar + selector.rng.normal(0.0, selector.params.jams.sigma_pert), 0.01, 1.0
            )
        )
        cand = TestTriple(parent.source_pos, parent.tau, s_new)
        key = cand.dedup_key()
        if key not in selector.executed and key not in local_seen:
            local_seen.add(key)
            candidates.append(cand)

    k_eff = int(selector.ctx.knn_indices.shape[1])
    if k_eff == 0:
        return
    for _ in range(n_nbr):
        parent = hist.viol_triples[int(selector.rng.integers(0, n_viols))]
        nbr_pos = int(
            selector.ctx.knn_indices[parent.source_pos, int(selector.rng.integers(0, k_eff))]
        )
        cand = TestTriple(nbr_pos, parent.tau, parent.s_bar)
        key = cand.dedup_key()
        if key not in selector.executed and key not in local_seen:
            local_seen.add(key)
            candidates.append(cand)


def sample_for_fixed_source(
    rng: np.random.Generator,
    viol_triples: list[TestTriple],
    pos: int,
    count: int,
    params: SelectorHyperparams,
) -> list[TestTriple]:
    """Generate half global random and half violation-perturbed ``(tau, s_bar)`` for ``pos``."""
    cands: list[TestTriple] = []
    n_global = count // 2
    for _ in range(n_global):
        tau = TRANSFORM_NAMES[int(rng.integers(0, NUM_TRANSFORMS))]
        cands.append(TestTriple(pos, tau, sample_s_bar(rng, 0.0, 1.0)))
    n_viols = len(viol_triples)
    for _ in range(count - n_global):
        parent = viol_triples[int(rng.integers(0, n_viols))]
        s_new = float(np.clip(parent.s_bar + rng.normal(0.0, params.jams.sigma_pert), 0.01, 1.0))
        cands.append(TestTriple(pos, parent.tau, s_new))
    return cands
