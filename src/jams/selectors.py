# Copyright (c) 2026 JAMS Authors.
"""Metamorphic test selectors: M1-M8, M3_high, M4_high, and ablations A1-A4."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from jams._surrogate_selectors import (
    AcquisitionSpec,
    BanditParams,
    JamsParams,
    JamsVariantFlags,
    LgbmParams,
    SelectorContext,
    SelectorHyperparams,
    SelectorInit,
    SurrogateHistory,
    TestTriple,
    acquisition_scores,
    append_local_perturbations,
    encode_triples,
    fit_lgbm_ensemble,
    pick_top_with_cap,
    sample_for_fixed_source,
    sample_s_bar,
)
from jams.seeding import make_rng
from jams.transforms import NUM_TRANSFORMS, TRANSFORM_NAMES, TRANSFORM_TO_IDX

if TYPE_CHECKING:
    from lightgbm import LGBMClassifier

__all__ = [
    "ALL_SELECTORS",
    "BanditParams",
    "BaseSelector",
    "JamsParams",
    "LgbmParams",
    "SelectorContext",
    "SelectorHyperparams",
    "TestTriple",
    "build_selector",
]

ALL_SELECTORS: tuple[str, ...] = (
    "M1",
    "M2",
    "M3",
    "M4",
    "M3_high",
    "M4_high",
    "M5",
    "M6",
    "M7",
    "M8",
    "A1",
    "A2",
    "A3",
    "A4",
)

BANDIT_SEVERITIES: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
HIGH_SEVERITY_MIN = 0.7


def _sample_unique_random_triple(
    rng: np.random.Generator,
    pool_size: int,
    executed: set[tuple[int, str, float]],
    local_seen: set[tuple[int, str, float]] | None = None,
) -> TestTriple:
    """Sample a uniformly random triple not present in ``executed`` or ``local_seen``."""
    for _ in range(1000):
        pos = int(rng.integers(0, pool_size))
        tau = TRANSFORM_NAMES[int(rng.integers(0, NUM_TRANSFORMS))]
        triple = TestTriple(source_pos=pos, tau=tau, s_bar=sample_s_bar(rng, 0.0, 1.0))
        key = triple.dedup_key()
        if key not in executed and (local_seen is None or key not in local_seen):
            return triple
    return TestTriple(
        source_pos=int(rng.integers(0, pool_size)),
        tau=TRANSFORM_NAMES[int(rng.integers(0, NUM_TRANSFORMS))],
        s_bar=sample_s_bar(rng, 0.0, 1.0),
    )


def _type_balanced_taus(count: int, rng: np.random.Generator) -> list[str]:
    """Generate ``count`` type-balanced transformation names in shuffled order."""
    base = count // NUM_TRANSFORMS
    rem = count % NUM_TRANSFORMS
    taus: list[str] = []
    for name in TRANSFORM_NAMES:
        taus.extend([name] * base)
    if rem > 0:
        extra_idx = rng.choice(NUM_TRANSFORMS, size=rem, replace=False)
        taus.extend(TRANSFORM_NAMES[int(i)] for i in extra_idx)
    return [taus[int(i)] for i in rng.permutation(len(taus))]


def _sample_sources_without_replacement(
    rng: np.random.Generator, pool_size: int, count: int
) -> list[int]:
    """Sample ``count`` source positions without replacement (with replacement for excess)."""
    if count <= pool_size:
        return [int(i) for i in rng.choice(pool_size, size=count, replace=False)]
    first = rng.choice(pool_size, size=pool_size, replace=False)
    extra = rng.choice(pool_size, size=count - pool_size, replace=True)
    return [int(i) for i in first] + [int(i) for i in extra]


class BaseSelector:
    """Common base state for all metamorphic test selectors."""

    def __init__(self, init: SelectorInit) -> None:
        """Initialize selector RNG, duplicate tracker, and diagnostic counters."""
        self.name = init.name
        self.ctx = init.ctx
        self.params = init.params
        self.budget = init.budget
        self.rng = make_rng(init.seed)
        self.executed: set[tuple[int, str, float]] = set()
        self.diagnostics: dict[str, int] = {"cap_relax_count": 0, "fallback_count": 0}

    @property
    def cap_relax_count(self) -> int:
        """Return total per-source cap relaxation events."""
        return self.diagnostics["cap_relax_count"]

    @property
    def fallback_count(self) -> int:
        """Return total fallback events."""
        return self.diagnostics["fallback_count"]

    def _register(self, triples: list[TestTriple]) -> list[TestTriple]:
        """Record selected triples in ``self.executed`` and return them."""
        for triple in triples:
            self.executed.add(triple.dedup_key())
        return triples

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Select up to ``n_select`` follow-up tests."""
        raise NotImplementedError

    def observe(self, triples: list[TestTriple], violations: np.ndarray) -> None:
        """Observe MUT violation outcomes ``V(q)`` for the latest batch."""
        _ = (triples, violations)


class UniformRandomSelector(BaseSelector):
    """M1: Uniform random selection of ``(x, tau, s_bar)``."""

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Draw ``n_select`` unique uniform random triples."""
        batch: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for _ in range(n_select):
            triple = _sample_unique_random_triple(
                self.rng, self.ctx.pool_size, self.executed, local_seen
            )
            local_seen.add(triple.dedup_key())
            batch.append(triple)
        return self._register(batch)


class TypeBalancedRandomSelector(BaseSelector):
    """M2: Type-balanced uniform random selection."""

    def __init__(self, init: SelectorInit) -> None:
        """Initialize type-balanced queue."""
        super().__init__(init)
        self._queue: list[str] = (
            _type_balanced_taus(init.budget, self.rng) if init.budget is not None else []
        )

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Draw ``n_select`` type-balanced random triples."""
        if len(self._queue) < n_select:
            self._queue.extend(_type_balanced_taus(max(n_select, self.params.batch_size), self.rng))
        taus = self._queue[:n_select]
        self._queue = self._queue[n_select:]

        batch: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for tau in taus:
            triple = self._draw_for_tau(tau, local_seen)
            local_seen.add(triple.dedup_key())
            batch.append(triple)
        return self._register(batch)

    def _draw_for_tau(self, tau: str, local_seen: set[tuple[int, str, float]]) -> TestTriple:
        """Sample a unique ``(x, tau, s_bar)`` for a fixed ``tau``."""
        for _ in range(1000):
            pos = int(self.rng.integers(0, self.ctx.pool_size))
            triple = TestTriple(source_pos=pos, tau=tau, s_bar=sample_s_bar(self.rng, 0.0, 1.0))
            key = triple.dedup_key()
            if key not in self.executed and key not in local_seen:
                return triple
        return TestTriple(
            source_pos=int(self.rng.integers(0, self.ctx.pool_size)),
            tau=tau,
            s_bar=sample_s_bar(self.rng, 0.0, 1.0),
        )


@dataclass(frozen=True)
class _UncertaintyConfig:
    """Configuration for uncertainty-ranked selectors."""

    metric: str = "gini"
    s_low: float = 0.0


class UncertaintySelector(BaseSelector):
    """M3, M4, M3_high, M4_high: Uncertainty-ranked source selection."""

    def __init__(self, init: SelectorInit, u_cfg: _UncertaintyConfig | None = None) -> None:
        """Rank sources deterministically by DeepGini or Margin."""
        super().__init__(init)
        cfg = u_cfg or _UncertaintyConfig()
        self._s_low = cfg.s_low
        order = (
            np.lexsort((init.ctx.source_indices, -init.ctx.source_ugini))
            if cfg.metric == "gini"
            else np.lexsort((init.ctx.source_indices, init.ctx.source_umargin))
        )
        self._ranked_sources = [int(i) for i in order]
        self._slot_cursor = 0
        self._tau_queue: list[str] = (
            _type_balanced_taus(init.budget, self.rng) if init.budget is not None else []
        )

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Select ``n_select`` follow-ups on top-ranked uncertain sources (3 per source)."""
        if len(self._tau_queue) < n_select:
            self._tau_queue.extend(
                _type_balanced_taus(max(n_select, self.params.batch_size), self.rng)
            )
        taus = self._tau_queue[:n_select]
        self._tau_queue = self._tau_queue[n_select:]

        batch: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        num_sources = len(self._ranked_sources)
        for tau in taus:
            source_rank = (self._slot_cursor // self.params.jams.k_cap) % num_sources
            pos = self._ranked_sources[source_rank]
            self._slot_cursor += 1
            triple = self._draw_s_bar(pos, tau, local_seen)
            local_seen.add(triple.dedup_key())
            batch.append(triple)
        return self._register(batch)

    def _draw_s_bar(
        self, pos: int, tau: str, local_seen: set[tuple[int, str, float]]
    ) -> TestTriple:
        """Draw a unique ``s_bar`` for ``(pos, tau)``."""
        for _ in range(500):
            triple = TestTriple(
                source_pos=pos, tau=tau, s_bar=sample_s_bar(self.rng, self._s_low, 1.0)
            )
            key = triple.dedup_key()
            if key not in self.executed and key not in local_seen:
                return triple
        return TestTriple(source_pos=pos, tau=tau, s_bar=sample_s_bar(self.rng, self._s_low, 1.0))


@dataclass
class _TripleArrays:
    """Vectorized embedding, tau-index, and severity arrays for diversity calculations."""

    emb: np.ndarray
    tau: np.ndarray
    s_bar: np.ndarray


class GreedyDiversitySelector(BaseSelector):
    """M5: Greedy farthest-first diversity testing over joint triple distance."""

    def __init__(self, init: SelectorInit) -> None:
        """Initialize selected-set arrays."""
        super().__init__(init)
        self._selected: list[TestTriple] = []

    def _to_arrays(self, triples: list[TestTriple]) -> _TripleArrays:
        """Convert a list of triples into vectorized numpy arrays."""
        count = len(triples)
        pos = np.fromiter((t.source_pos for t in triples), dtype=np.int64, count=count)
        return _TripleArrays(
            emb=self.ctx.embeddings[pos],
            tau=np.fromiter(
                (TRANSFORM_TO_IDX[t.tau] for t in triples), dtype=np.int64, count=count
            ),
            s_bar=np.fromiter((t.s_bar for t in triples), dtype=np.float32, count=count),
        )

    def _min_dist_to_selected(self, cand: _TripleArrays, ref: _TripleArrays) -> np.ndarray:
        """Compute minimum triple distance from each candidate to the reference set."""
        inv_mx = 1.0 / max(self.ctx.median_dist, 1e-12)
        emb_dist = np.linalg.norm(cand.emb[:, None, :] - ref.emb[None, :, :], axis=2) * inv_mx
        tau_dist = (cand.tau[:, None] != ref.tau[None, :]).astype(np.float32)
        s_dist = np.abs(cand.s_bar[:, None] - ref.s_bar[None, :])
        return np.min((emb_dist + tau_dist + s_dist) / 3.0, axis=1)

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Select 1 initial random triple, then greedy diverse batches of ``n_select``."""
        if not self._selected:
            first = _sample_unique_random_triple(self.rng, self.ctx.pool_size, self.executed)
            self._selected.append(first)
            return self._register([first])

        shortlist = self._sample_shortlist(max(self.params.m_div, n_select))
        cand_arr = self._to_arrays(shortlist)
        min_dists = self._min_dist_to_selected(cand_arr, self._to_arrays(self._selected))
        inv_mx = 1.0 / max(self.ctx.median_dist, 1e-12)

        chosen: list[TestTriple] = []
        for _ in range(n_select):
            best_idx = int(np.argmax(min_dists))
            triple = shortlist[best_idx]
            chosen.append(triple)
            self._selected.append(triple)

            d_emb = np.linalg.norm(cand_arr.emb - cand_arr.emb[best_idx], axis=1) * inv_mx
            d_tau = (cand_arr.tau != cand_arr.tau[best_idx]).astype(np.float32)
            d_s = np.abs(cand_arr.s_bar - cand_arr.s_bar[best_idx])
            min_dists = np.minimum(min_dists, (d_emb + d_tau + d_s) / 3.0)
            min_dists[best_idx] = -np.inf

        return self._register(chosen)

    def _sample_shortlist(self, target_m: int) -> list[TestTriple]:
        """Sample ``target_m`` unique unused uniform random triples."""
        shortlist: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for _ in range(target_m):
            triple = _sample_unique_random_triple(
                self.rng, self.ctx.pool_size, self.executed, local_seen
            )
            local_seen.add(triple.dedup_key())
            shortlist.append(triple)
        return shortlist


class _BanditMLP(nn.Module):
    """Single-hidden-layer ReLU MLP for M6 contextual bandit stages."""

    def __init__(self, in_dim: int, out_dim: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw arm logits."""
        return self.net(x)


@dataclass
class _BanditHistory:
    """Observed history buffers for M6 contextual bandit."""

    contexts: list[np.ndarray] = field(default_factory=list)
    taus: list[int] = field(default_factory=list)
    sevs: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


@dataclass
class _BanditState:
    """Stage 1 / Stage 2 MLPs, optimizers, and history."""

    stage1: _BanditMLP
    stage2: _BanditMLP
    opt1: torch.optim.Adam
    opt2: torch.optim.Adam
    hist: _BanditHistory = field(default_factory=_BanditHistory)
    trained: bool = False


class ContextualBanditSelector(BaseSelector):
    """M6: Two-stage epsilon-greedy neural contextual bandit over fixed random sources."""

    def __init__(self, init: SelectorInit) -> None:
        """Initialize fixed source queue and Stage 1 / Stage 2 MLPs on CPU."""
        super().__init__(init)
        initial_count = init.budget if init.budget is not None else init.ctx.pool_size
        self._source_queue = _sample_sources_without_replacement(
            self.rng, init.ctx.pool_size, initial_count
        )
        self._cursor = 0

        emb_dim = int(init.ctx.embeddings.shape[1])
        torch_gen = torch.Generator().manual_seed(init.seed + 17)
        stage1 = _BanditMLP(emb_dim + 1, NUM_TRANSFORMS)
        stage2 = _BanditMLP(emb_dim + 1 + NUM_TRANSFORMS, len(BANDIT_SEVERITIES))
        self._reset_weights(stage1, torch_gen)
        self._reset_weights(stage2, torch_gen)
        self._bm = _BanditState(
            stage1=stage1,
            stage2=stage2,
            opt1=torch.optim.Adam(stage1.parameters(), lr=init.params.bandit.lr),
            opt2=torch.optim.Adam(stage2.parameters(), lr=init.params.bandit.lr),
        )

    @staticmethod
    def _reset_weights(module: nn.Module, gen: torch.Generator) -> None:
        """Deterministically initialize MLP linear weights using a dedicated generator."""
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                bound = 1.0 / math.sqrt(layer.in_features)
                with torch.no_grad():
                    layer.weight.uniform_(-bound, bound, generator=gen)
                    layer.bias.uniform_(-bound, bound, generator=gen)

    def _context_vec(self, pos: int) -> np.ndarray:
        """Return 33-d source context ``[h(x), u_Gini(x)]``."""
        return np.concatenate(
            [self.ctx.embeddings[pos], np.array([self.ctx.source_ugini[pos]], dtype=np.float32)]
        )

    def _next_sources(self, n_select: int) -> list[int]:
        """Pop the next ``n_select`` assigned source positions."""
        while self._cursor + n_select > len(self._source_queue):
            self._source_queue.extend(
                _sample_sources_without_replacement(
                    self.rng, self.ctx.pool_size, max(n_select, self.params.batch_size)
                )
            )
        sources = self._source_queue[self._cursor : self._cursor + n_select]
        self._cursor += n_select
        return sources

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Select ``(tau, s_bar)`` for the next ``n_select`` fixed random sources."""
        sources = self._next_sources(n_select)
        batch: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for pos in sources:
            if not self._bm.trained:
                tau_idx = int(self.rng.integers(0, NUM_TRANSFORMS))
                sev_idx = int(self.rng.integers(0, len(BANDIT_SEVERITIES)))
                triple = self._resolve_non_duplicate(pos, tau_idx, sev_idx, local_seen)
            else:
                triple = self._select_trained_action(pos, local_seen)
            local_seen.add(triple.dedup_key())
            batch.append(triple)
        return self._register(batch)

    def _resolve_non_duplicate(
        self,
        pos: int,
        tau_idx: int,
        sev_idx: int,
        local_seen: set[tuple[int, str, float]],
    ) -> TestTriple:
        """Return ``(pos, tau, s_bar)`` or next unused grid action on collision."""
        first = TestTriple(pos, TRANSFORM_NAMES[tau_idx], BANDIT_SEVERITIES[sev_idx])
        if first.dedup_key() not in self.executed and first.dedup_key() not in local_seen:
            return first
        for alt_tau in range(NUM_TRANSFORMS):
            for s_val in BANDIT_SEVERITIES:
                cand = TestTriple(pos, TRANSFORM_NAMES[alt_tau], s_val)
                if cand.dedup_key() not in self.executed and cand.dedup_key() not in local_seen:
                    return cand
        return first

    def _select_trained_action(
        self, pos: int, local_seen: set[tuple[int, str, float]]
    ) -> TestTriple:
        """Select ``(tau, j)`` via two-stage epsilon-greedy MLP policy."""
        c_vec = self._context_vec(pos)
        with torch.no_grad():
            tau_scores = torch.sigmoid(self._bm.stage1(torch.from_numpy(c_vec).unsqueeze(0)))
            tau_scores_np = tau_scores.squeeze(0).numpy()

        if float(self.rng.random()) < self.params.bandit.epsilon:
            tau_order = [int(i) for i in self.rng.permutation(NUM_TRANSFORMS)]
        else:
            tau_order = [int(i) for i in np.argsort(-tau_scores_np, kind="mergesort")]

        explore_sev = float(self.rng.random()) < self.params.bandit.epsilon
        for tau_idx in tau_order:
            onehot = np.zeros(NUM_TRANSFORMS, dtype=np.float32)
            onehot[tau_idx] = 1.0
            s2_in = torch.from_numpy(np.concatenate([c_vec, onehot])).unsqueeze(0)
            with torch.no_grad():
                sev_scores = torch.sigmoid(self._bm.stage2(s2_in)).squeeze(0).numpy()
            sev_order = (
                [int(i) for i in self.rng.permutation(len(BANDIT_SEVERITIES))]
                if explore_sev
                else [int(i) for i in np.argsort(-sev_scores, kind="mergesort")]
            )
            for sev_idx in sev_order:
                cand = TestTriple(pos, TRANSFORM_NAMES[tau_idx], BANDIT_SEVERITIES[sev_idx])
                if cand.dedup_key() not in self.executed and cand.dedup_key() not in local_seen:
                    return cand

        return TestTriple(pos, TRANSFORM_NAMES[tau_order[0]], BANDIT_SEVERITIES[-1])

    def _train_step(
        self,
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        idx: np.ndarray,
        loss_fn: nn.BCEWithLogitsLoss,
    ) -> None:
        """Run one mini-batch gradient step on both bandit stages."""
        c_all, s2_all, tau_all, sev_all, v_all = arrays
        rows = torch.arange(len(idx))
        by = torch.from_numpy(v_all[idx])

        self._bm.opt1.zero_grad()
        loss_fn(self._bm.stage1(torch.from_numpy(c_all[idx]))[rows, tau_all[idx]], by).backward()
        self._bm.opt1.step()

        self._bm.opt2.zero_grad()
        loss_fn(self._bm.stage2(torch.from_numpy(s2_all[idx]))[rows, sev_all[idx]], by).backward()
        self._bm.opt2.step()

    def _fit_bandit_mlps(self) -> None:
        """Train Stage 1 and Stage 2 MLPs on all observed bandit history."""
        c_all = np.stack(self._bm.hist.contexts, axis=0)
        tau_all = np.asarray(self._bm.hist.taus, dtype=np.int64)
        sev_all = np.asarray(self._bm.hist.sevs, dtype=np.int64)
        v_all = np.asarray(self._bm.hist.rewards, dtype=np.float32)

        onehot = np.zeros((len(tau_all), NUM_TRANSFORMS), dtype=np.float32)
        onehot[np.arange(len(tau_all)), tau_all] = 1.0
        arrays = (c_all, np.concatenate([c_all, onehot], axis=1), tau_all, sev_all, v_all)

        loss_fn = nn.BCEWithLogitsLoss()
        bs = self.params.bandit.batch_size
        self._bm.stage1.train()
        self._bm.stage2.train()
        for _ in range(self.params.bandit.epochs):
            perm = self.rng.permutation(len(tau_all))
            for start in range(0, len(tau_all), bs):
                self._train_step(arrays, perm[start : start + bs], loss_fn)
        self._bm.stage1.eval()
        self._bm.stage2.eval()
        self._bm.trained = True

    def observe(self, triples: list[TestTriple], violations: np.ndarray) -> None:
        """Append batch observations and update both MLPs for 10 epochs."""
        for triple, viol in zip(triples, violations, strict=True):
            self._bm.hist.contexts.append(self._context_vec(triple.source_pos))
            self._bm.hist.taus.append(TRANSFORM_TO_IDX[triple.tau])
            s_val = triple.s_bar
            sev_idx = min(
                range(len(BANDIT_SEVERITIES)),
                key=lambda idx, target=s_val: abs(BANDIT_SEVERITIES[idx] - target),
            )
            self._bm.hist.sevs.append(sev_idx)
            self._bm.hist.rewards.append(float(viol))
        self._fit_bandit_mlps()


class OfflineSurrogateSelector(BaseSelector):
    """M7: Frozen offline LightGBM ensemble trained once on initial random samples."""

    def __init__(self, init: SelectorInit) -> None:
        """Initialize offline surrogate state."""
        super().__init__(init)
        self._b_init = (
            round(init.params.m7_init_frac * init.budget)
            if init.budget is not None
            else init.params.m7_time_init
        )
        self._hist = SurrogateHistory(used=np.zeros(init.ctx.pool_size, dtype=np.int64))
        self._ensemble: list[LGBMClassifier] | None = None
        self._frozen = False
        self._fallback_selector: UncertaintySelector | None = None
        self._fallback_seed = init.seed + 999

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Run uniform init up to ``B_init``, then score random candidates with frozen ensemble."""
        observed = len(self._hist.obs_v)
        if observed < self._b_init:
            return self._register(
                self._sample_uniform_batch(min(n_select, self._b_init - observed))
            )

        if not self._frozen:
            self._freeze_surrogate()

        if self._fallback_selector is not None:
            self._fallback_selector.executed = self.executed
            return self._register(self._fallback_selector.select_batch(n_select))

        candidates = self._sample_uniform_batch(max(self.params.jams.m_candidates, n_select))
        if self._ensemble is None:
            return self._register(candidates[:n_select])
        acq = AcquisitionSpec(
            self.ctx, self._hist.viol_counts, self.params.jams.beta, self.params.jams.alpha
        )
        scores = acquisition_scores(self._ensemble, candidates, acq)
        chosen, relaxed = pick_top_with_cap(
            candidates, scores, self._hist.used, n_select, self.params.jams.k_cap
        )
        self.diagnostics["cap_relax_count"] += relaxed
        return self._register(chosen)

    def _sample_uniform_batch(self, count: int) -> list[TestTriple]:
        """Sample ``count`` unique unused uniform random triples."""
        batch: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for _ in range(count):
            triple = _sample_unique_random_triple(
                self.rng, self.ctx.pool_size, self.executed, local_seen
            )
            local_seen.add(triple.dedup_key())
            batch.append(triple)
        return batch

    def _freeze_surrogate(self) -> None:
        """Fit ensemble once on ``D_0`` or fall back to M3 if violations < ``V_min``."""
        self._frozen = True
        y_arr = np.asarray(self._hist.obs_v, dtype=np.int64)
        if int(np.sum(y_arr)) < self.params.jams.v_min:
            self.diagnostics["fallback_count"] += 1
            self._fallback_selector = UncertaintySelector(
                SelectorInit(
                    "M7_fallback_M3", self.ctx, self.params, self._fallback_seed, self.budget
                )
            )
            return
        self._ensemble = fit_lgbm_ensemble(
            np.concatenate(self._hist.obs_x, axis=0), y_arr, self.params.lgbm, self.rng
        )

    def observe(self, triples: list[TestTriple], violations: np.ndarray) -> None:
        """Update observed history, per-source usage, and novelty counters."""
        if not self._frozen:
            self._hist.obs_x.append(encode_triples(triples, self.ctx, include_ugini=True))
        for triple, viol in zip(triples, violations, strict=True):
            v_int = int(viol)
            self._hist.obs_v.append(v_int)
            self._hist.used[triple.source_pos] += 1
            if v_int == 1:
                pred_cls = int(self.ctx.source_preds[triple.source_pos])
                self._hist.viol_counts[pred_cls, TRANSFORM_TO_IDX[triple.tau]] += 1


class JAMSSelector(BaseSelector):
    """M8 (JAMS) and ablations A1, A3, A4."""

    def __init__(self, init: SelectorInit, flags: JamsVariantFlags | None = None) -> None:
        """Initialize JAMS selector and optional ablation flags."""
        super().__init__(init)
        self._flags = flags or JamsVariantFlags()
        self._alpha = (
            init.params.jams.alpha
            if self._flags.alpha_override is None
            else self._flags.alpha_override
        )
        self._warm_target = (
            min(init.params.jams.b0, init.budget)
            if init.budget is not None
            else init.params.jams.b0
        )
        self._warm_selector = UncertaintySelector(
            SelectorInit(
                f"{init.name}_warm_M3", init.ctx, init.params, init.seed + 101, init.budget
            )
        )
        self._hist = SurrogateHistory(used=np.zeros(init.ctx.pool_size, dtype=np.int64))

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Run warm start, fallback if needed, or JAMS online surrogate selection."""
        observed = len(self._hist.obs_v)
        if observed < self._warm_target:
            self._warm_selector.executed = self.executed
            return self._register(
                self._warm_selector.select_batch(min(n_select, self._warm_target - observed))
            )

        if len(self._hist.viol_triples) < self.params.jams.v_min:
            self.diagnostics["fallback_count"] += 1
            self._warm_selector.executed = self.executed
            return self._register(self._warm_selector.select_batch(n_select))

        ensemble = fit_lgbm_ensemble(
            np.concatenate(self._hist.obs_x, axis=0),
            np.asarray(self._hist.obs_v, dtype=np.int64),
            self.params.lgbm,
            self.rng,
        )
        candidates = self._generate_candidates(max(self.params.jams.m_candidates, n_select))
        acq = AcquisitionSpec(
            self.ctx,
            self._hist.viol_counts,
            self.params.jams.beta,
            self._alpha,
            include_ugini=self._flags.include_ugini,
        )
        scores = acquisition_scores(ensemble, candidates, acq)
        chosen, relaxed = pick_top_with_cap(
            candidates, scores, self._hist.used, n_select, self.params.jams.k_cap
        )
        self.diagnostics["cap_relax_count"] += relaxed
        if self._flags.randomize_transform:
            chosen = self._replace_with_random_transforms(chosen)
        return self._register(chosen)

    def _generate_candidates(self, target_m: int) -> list[TestTriple]:
        """Generate half global random and half violation-centered local candidates."""
        candidates: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        n_global = target_m // 2
        n_sev = target_m // 4
        n_nbr = target_m - n_global - n_sev

        for _ in range(n_global):
            triple = _sample_unique_random_triple(
                self.rng, self.ctx.pool_size, self.executed, local_seen
            )
            local_seen.add(triple.dedup_key())
            candidates.append(triple)

        append_local_perturbations(self, self._hist, candidates, local_seen, (n_sev, n_nbr))
        while len(candidates) < target_m:
            triple = _sample_unique_random_triple(
                self.rng, self.ctx.pool_size, self.executed, local_seen
            )
            local_seen.add(triple.dedup_key())
            candidates.append(triple)
        return candidates

    def _replace_with_random_transforms(self, chosen: list[TestTriple]) -> list[TestTriple]:
        """Replace ``(tau, s_bar)`` with type-balanced ``tau`` and uniform ``s_bar`` (A3)."""
        taus = _type_balanced_taus(len(chosen), self.rng)
        replaced: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for orig, tau in zip(chosen, taus, strict=True):
            picked = TestTriple(orig.source_pos, tau, sample_s_bar(self.rng, 0.0, 1.0))
            for _ in range(500):
                cand = TestTriple(orig.source_pos, tau, sample_s_bar(self.rng, 0.0, 1.0))
                if cand.dedup_key() not in self.executed and cand.dedup_key() not in local_seen:
                    picked = cand
                    break
            local_seen.add(picked.dedup_key())
            replaced.append(picked)
        return replaced

    def observe(self, triples: list[TestTriple], violations: np.ndarray) -> None:
        """Append observations and update violation archive and novelty counts."""
        self._hist.obs_x.append(
            encode_triples(triples, self.ctx, include_ugini=self._flags.include_ugini)
        )
        for triple, viol in zip(triples, violations, strict=True):
            v_int = int(viol)
            self._hist.obs_v.append(v_int)
            self._hist.used[triple.source_pos] += 1
            if v_int == 1:
                self._hist.viol_triples.append(triple)
                pred_cls = int(self.ctx.source_preds[triple.source_pos])
                self._hist.viol_counts[pred_cls, TRANSFORM_TO_IDX[triple.tau]] += 1


class FixedSourcesJAMSSelector(BaseSelector):
    """A2: JAMS ablation over fixed upfront random sources."""

    def __init__(self, init: SelectorInit) -> None:
        """Sample fixed sources upfront and initialize surrogate state."""
        super().__init__(init)
        initial_count = init.budget if init.budget is not None else init.ctx.pool_size
        self._source_queue = _sample_sources_without_replacement(
            self.rng, init.ctx.pool_size, initial_count
        )
        self._cursor = 0
        self._warm_target = (
            min(init.params.jams.b0, init.budget)
            if init.budget is not None
            else init.params.jams.b0
        )
        self._hist = SurrogateHistory(used=np.zeros(init.ctx.pool_size, dtype=np.int64))

    def _next_sources(self, n_select: int) -> list[int]:
        """Pop the next ``n_select`` assigned sources."""
        while self._cursor + n_select > len(self._source_queue):
            self._source_queue.extend(
                _sample_sources_without_replacement(
                    self.rng, self.ctx.pool_size, max(n_select, self.params.batch_size)
                )
            )
        sources = self._source_queue[self._cursor : self._cursor + n_select]
        self._cursor += n_select
        return sources

    def select_batch(self, n_select: int) -> list[TestTriple]:
        """Select ``(tau, s_bar)`` for the next batch of fixed sources."""
        observed = len(self._hist.obs_v)
        if observed < self._warm_target:
            sources = self._next_sources(min(n_select, self._warm_target - observed))
            return self._register(self._random_for_sources(sources))

        sources = self._next_sources(n_select)
        if len(self._hist.viol_triples) < self.params.jams.v_min:
            self.diagnostics["fallback_count"] += 1
            return self._register(self._random_for_sources(sources))

        ensemble = fit_lgbm_ensemble(
            np.concatenate(self._hist.obs_x, axis=0),
            np.asarray(self._hist.obs_v, dtype=np.int64),
            self.params.lgbm,
            self.rng,
        )
        per_source = max(2, self.params.jams.m_candidates // max(1, len(sources)))
        all_cands = [
            cand
            for pos in sources
            for cand in sample_for_fixed_source(
                self.rng, self._hist.viol_triples, pos, per_source, self.params
            )
        ]
        acq = AcquisitionSpec(
            self.ctx, self._hist.viol_counts, self.params.jams.beta, self.params.jams.alpha
        )
        scores = acquisition_scores(ensemble, all_cands, acq)
        return self._register(self._pick_per_source(all_cands, scores, len(sources), per_source))

    def _pick_per_source(
        self,
        all_cands: list[TestTriple],
        scores: np.ndarray,
        num_sources: int,
        per_source: int,
    ) -> list[TestTriple]:
        """Pick the highest-scoring unused candidate for each assigned source."""
        chosen: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for src_i in range(num_sources):
            start = src_i * per_source
            order = np.argsort(-scores[start : start + per_source], kind="mergesort")
            picked = all_cands[start + int(order[0])]
            for idx in order:
                cand = all_cands[start + int(idx)]
                if cand.dedup_key() not in self.executed and cand.dedup_key() not in local_seen:
                    picked = cand
                    break
            local_seen.add(picked.dedup_key())
            chosen.append(picked)
        return chosen

    def _random_for_sources(self, sources: list[int]) -> list[TestTriple]:
        """Assign random unused ``(tau, s_bar)`` to each fixed source."""
        batch: list[TestTriple] = []
        local_seen: set[tuple[int, str, float]] = set()
        for pos in sources:
            picked = TestTriple(
                pos,
                TRANSFORM_NAMES[int(self.rng.integers(0, NUM_TRANSFORMS))],
                sample_s_bar(self.rng, 0.0, 1.0),
            )
            for _ in range(500):
                cand = TestTriple(
                    pos,
                    TRANSFORM_NAMES[int(self.rng.integers(0, NUM_TRANSFORMS))],
                    sample_s_bar(self.rng, 0.0, 1.0),
                )
                if cand.dedup_key() not in self.executed and cand.dedup_key() not in local_seen:
                    picked = cand
                    break
            local_seen.add(picked.dedup_key())
            batch.append(picked)
        return batch

    def observe(self, triples: list[TestTriple], violations: np.ndarray) -> None:
        """Append observations and update violation archive and novelty counts."""
        self._hist.obs_x.append(encode_triples(triples, self.ctx, include_ugini=True))
        for triple, viol in zip(triples, violations, strict=True):
            v_int = int(viol)
            self._hist.obs_v.append(v_int)
            if v_int == 1:
                self._hist.viol_triples.append(triple)
                pred_cls = int(self.ctx.source_preds[triple.source_pos])
                self._hist.viol_counts[pred_cls, TRANSFORM_TO_IDX[triple.tau]] += 1


def build_selector(
    selector_name: str,
    ctx: SelectorContext,
    params: SelectorHyperparams,
    seed: int,
    budget: int | None = None,
) -> BaseSelector:
    """Instantiate a selector by name.

    Args:
        selector_name: One of ``ALL_SELECTORS``.
        ctx: Black-box ``SelectorContext``.
        params: Selector hyperparameters.
        seed: Run seed.
        budget: Total query budget, or ``None`` for wall-clock time-budgeted runs.

    Returns:
        Instantiated ``BaseSelector`` subclass.

    Raises:
        ValueError: If ``selector_name`` is unknown.

    """
    init = SelectorInit(name=selector_name, ctx=ctx, params=params, seed=seed, budget=budget)
    builders: dict[str, Any] = {
        "M1": lambda: UniformRandomSelector(init),
        "M2": lambda: TypeBalancedRandomSelector(init),
        "M3": lambda: UncertaintySelector(init, _UncertaintyConfig("gini", 0.0)),
        "M4": lambda: UncertaintySelector(init, _UncertaintyConfig("margin", 0.0)),
        "M3_high": lambda: UncertaintySelector(init, _UncertaintyConfig("gini", HIGH_SEVERITY_MIN)),
        "M4_high": lambda: UncertaintySelector(
            init, _UncertaintyConfig("margin", HIGH_SEVERITY_MIN)
        ),
        "M5": lambda: GreedyDiversitySelector(init),
        "M6": lambda: ContextualBanditSelector(init),
        "M7": lambda: OfflineSurrogateSelector(init),
        "M8": lambda: JAMSSelector(init),
        "A1": lambda: JAMSSelector(init, JamsVariantFlags(alpha_override=0.0)),
        "A2": lambda: FixedSourcesJAMSSelector(init),
        "A3": lambda: JAMSSelector(init, JamsVariantFlags(randomize_transform=True)),
        "A4": lambda: JAMSSelector(init, JamsVariantFlags(include_ugini=False)),
    }
    builder = builders.get(selector_name)
    if builder is None:
        msg = f"Unknown selector name: {selector_name!r}"
        raise ValueError(msg)
    return builder()
