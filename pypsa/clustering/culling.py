# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Functions for culling (deterministic removal) of network components.

This module provides functionality to simplify networks by removing components
rather than merging them, enabling deterministic approximation of historical
network states and animation of network growth.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypsa import Network

logger = logging.getLogger(__name__)


# =============================================================================
# Data Structures
# =============================================================================


@dataclass
class CullingResult:
    """Result of network culling operation.

    Attributes
    ----------
    n : Network
        The culled network with components removed.
    retained_buses : pd.Index
        Index of buses that were retained.
    retained_components : dict[str, pd.Index]
        Dictionary mapping component names to indices of retained components.
    component_scores : dict[str, pd.Series]
        Dictionary mapping component names to their computed scores.
    threshold : float
        The threshold value used (0.0-1.0).

    """

    n: Any  # Network
    retained_buses: pd.Index
    retained_components: dict[str, pd.Index]
    component_scores: dict[str, pd.Series]
    threshold: float


# =============================================================================
# Scorer Protocol and Implementations
# =============================================================================


@runtime_checkable
class ComponentScorer(Protocol):
    """Protocol for component scoring strategies.

    Implement this protocol to create custom scoring strategies for culling.
    Higher scores indicate higher priority for retention.

    """

    def score_buses(self, n: Network) -> pd.Series:
        """Score buses for culling priority.

        Parameters
        ----------
        n : Network
            The network to score.

        Returns
        -------
        pd.Series
            Scores indexed by bus names. Higher scores = retained first.

        """
        ...

    def score_one_port(self, n: Network, component: str) -> pd.Series:
        """Score one-port components for culling priority.

        Parameters
        ----------
        n : Network
            The network to score.
        component : str
            The component type name (e.g., "Generator", "Load").

        Returns
        -------
        pd.Series
            Scores indexed by component names. Higher scores = retained first.

        """
        ...

    def score_branches(self, n: Network, component: str) -> pd.Series:
        """Score branch components for culling priority.

        Parameters
        ----------
        n : Network
            The network to score.
        component : str
            The component type name (e.g., "Line", "Link").

        Returns
        -------
        pd.Series
            Scores indexed by component names. Higher scores = retained first.

        """
        ...


def _get_capacity_column(
    static: pd.DataFrame, prefer_s_nom: bool = False
) -> str | None:
    """Get the capacity column name from a static DataFrame."""
    if prefer_s_nom and "s_nom" in static.columns:
        return "s_nom"
    if "p_nom" in static.columns:
        return "p_nom"
    if "e_nom" in static.columns:
        return "e_nom"
    if "s_nom" in static.columns:
        return "s_nom"
    return None


def _score_by_capacity(static: pd.DataFrame, prefer_s_nom: bool = False) -> pd.Series:
    """Score components by their capacity column."""
    if len(static) == 0:
        return pd.Series(dtype=float)

    cap_col = _get_capacity_column(static, prefer_s_nom)
    if cap_col:
        return static[cap_col].fillna(0).abs()
    if "p_set" in static.columns:
        return static["p_set"].fillna(0).abs()
    return pd.Series(1.0, index=static.index)


class CapacityScorer:
    """Score components by their power/energy capacity.

    For buses, scores are computed as the sum of connected generator, load,
    and storage capacities. For individual components, scores are based on
    their p_nom, s_nom, or e_nom attributes.

    """

    def score_buses(self, n: Network) -> pd.Series:
        """Score buses by total connected generation/load capacity."""
        scores = pd.Series(0.0, index=n.c.buses.static.index)

        # Component configs: (component_accessor, capacity_attr, aggregation)
        configs = [
            (n.c.generators.static, "p_nom", "sum"),
            (n.c.storage_units.static, "p_nom", "sum"),
            (n.c.stores.static, "e_nom", "sum"),
        ]

        for static, attr, _ in configs:
            if len(static) > 0 and attr in static.columns:
                bus_capacity = static.groupby("bus")[attr].sum()
                scores = scores.add(bus_capacity, fill_value=0)

        # Loads use absolute p_set
        load_static = n.c.loads.static
        if len(load_static) > 0 and "p_set" in load_static.columns:
            bus_load = load_static.groupby("bus")["p_set"].apply(
                lambda x: x.abs().sum()
            )
            scores = scores.add(bus_load, fill_value=0)

        return scores

    def score_one_port(self, n: Network, component: str) -> pd.Series:
        """Score one-port by its capacity attribute."""
        return _score_by_capacity(n.c[component].static)

    def score_branches(self, n: Network, component: str) -> pd.Series:
        """Score branches by their capacity."""
        return _score_by_capacity(n.c[component].static, prefer_s_nom=True)


class BuildYearScorer:
    """Score components by build year (older = higher priority).

    This scorer prioritizes older infrastructure, making it suitable for
    simulating historical network states where older components were built
    first.

    """

    def _invert_years_to_scores(
        self, years: pd.Series, default_value: float = 1.0
    ) -> pd.Series:
        """Convert build years to scores (older = higher)."""
        valid_years = years[years > 0]
        if len(valid_years) == 0:
            return pd.Series(default_value, index=years.index)

        max_year = valid_years.max()
        return (max_year - years + 1).where(years > 0, 0)

    def score_buses(self, n: Network) -> pd.Series:
        """Score buses by earliest connected component build year."""
        scores = pd.Series(float("inf"), index=n.c.buses.static.index)

        for component in n.one_port_components:
            static = n.c[component].static
            if (
                len(static) > 0
                and "build_year" in static.columns
                and "bus" in static.columns
            ):
                valid = static[static["build_year"] > 0]
                if len(valid) > 0:
                    min_years = valid.groupby("bus")["build_year"].min()
                    for bus, year in min_years.items():
                        if bus in scores.index:
                            scores[bus] = min(scores[bus], year)

        # Invert: older years get higher scores
        valid_scores = scores[scores != float("inf")]
        if len(valid_scores) > 0:
            max_year = valid_scores.max()
            scores = scores.replace(float("inf"), max_year + 1)
            scores = max_year - scores + 1
        else:
            scores = pd.Series(1.0, index=n.c.buses.static.index)

        return scores

    def score_one_port(self, n: Network, component: str) -> pd.Series:
        """Score one-port by build year (older = higher)."""
        static = n.c[component].static

        if len(static) == 0:
            return pd.Series(dtype=float)

        if "build_year" not in static.columns:
            return pd.Series(1.0, index=static.index)

        return self._invert_years_to_scores(static["build_year"].fillna(0))

    def score_branches(self, n: Network, component: str) -> pd.Series:
        """Score branches by build year (older = higher)."""
        return self.score_one_port(n, component)


class CapitalCostScorer:
    """Score components by capital cost (higher cost = higher priority).

    Components with higher capital investment are prioritized, which can
    represent the idea that expensive infrastructure is built early or
    is more important to retain.

    """

    def _score_by_cost_times_capacity(
        self, static: pd.DataFrame, prefer_s_nom: bool = False
    ) -> pd.Series:
        """Score by capital_cost * capacity."""
        if len(static) == 0:
            return pd.Series(dtype=float)

        if "capital_cost" not in static.columns:
            return pd.Series(1.0, index=static.index)

        cap_col = _get_capacity_column(static, prefer_s_nom)
        capacity = (
            static[cap_col].fillna(0) if cap_col else pd.Series(1.0, index=static.index)
        )

        return (static["capital_cost"].fillna(0) * capacity).abs()

    def score_buses(self, n: Network) -> pd.Series:
        """Score buses by total connected capital cost."""
        scores = pd.Series(0.0, index=n.c.buses.static.index)

        for component in n.one_port_components:
            static = n.c[component].static
            if (
                len(static) > 0
                and "capital_cost" in static.columns
                and "bus" in static.columns
            ):
                cap_col = _get_capacity_column(static)
                if cap_col:
                    cost = static["capital_cost"].fillna(0) * static[cap_col].fillna(0)
                else:
                    cost = static["capital_cost"].fillna(0)

                bus_cost = cost.groupby(static["bus"]).sum()
                scores = scores.add(bus_cost, fill_value=0)

        return scores

    def score_one_port(self, n: Network, component: str) -> pd.Series:
        """Score by capital_cost * capacity."""
        return self._score_by_cost_times_capacity(n.c[component].static)

    def score_branches(self, n: Network, component: str) -> pd.Series:
        """Score branches by capital_cost * capacity."""
        return self._score_by_cost_times_capacity(
            n.c[component].static, prefer_s_nom=True
        )


class RandomScorer:
    """Score components randomly (requires seed for reproducibility).

    Useful for creating randomized network subsets while maintaining
    determinism through seed control.

    """

    def __init__(self, seed: int | None = None) -> None:
        """Initialize with optional random seed."""
        self.rng = np.random.default_rng(seed)

    def _random_scores(self, index: pd.Index) -> pd.Series:
        """Generate random scores for an index."""
        if len(index) == 0:
            return pd.Series(dtype=float)
        return pd.Series(self.rng.random(len(index)), index=index)

    def score_buses(self, n: Network) -> pd.Series:
        """Generate random scores for buses."""
        return self._random_scores(n.c.buses.static.index)

    def score_one_port(self, n: Network, component: str) -> pd.Series:
        """Generate random scores for one-port components."""
        return self._random_scores(n.c[component].static.index)

    def score_branches(self, n: Network, component: str) -> pd.Series:
        """Generate random scores for branch components."""
        return self._random_scores(n.c[component].static.index)


# Registry of built-in scorers
SCORING_STRATEGIES: dict[str, type] = {
    "capacity": CapacityScorer,
    "build_year": BuildYearScorer,
    "capital_cost": CapitalCostScorer,
    "random": RandomScorer,
}


# =============================================================================
# Branch Culling Strategies
# =============================================================================


@runtime_checkable
class BranchCullingStrategy(Protocol):
    """Protocol for branch culling strategies.

    Implement this protocol to create custom strategies for handling
    branches when their endpoints are culled.

    """

    def should_retain(
        self,
        n: Network,
        component: str,
        idx: str,
        retained_buses: pd.Index,
        branch_scores: pd.Series,
        threshold_score: float,
    ) -> bool:
        """Determine if a branch should be retained."""
        ...


class EndpointRequiredStrategy:
    """Retain branch only if BOTH endpoints are retained.

    This is the default strategy that ensures the culled network
    remains a valid subgraph of the original.

    """

    def should_retain(
        self,
        n: Network,
        component: str,
        idx: str,
        retained_buses: pd.Index,
        branch_scores: pd.Series,
        threshold_score: float,
    ) -> bool:
        """Check if both endpoints are in retained buses."""
        row = n.c[component].static.loc[idx]
        return row.bus0 in retained_buses and row.bus1 in retained_buses


class AnyEndpointStrategy:
    """Retain branch if AT LEAST ONE endpoint is retained."""

    def should_retain(
        self,
        n: Network,
        component: str,
        idx: str,
        retained_buses: pd.Index,
        branch_scores: pd.Series,
        threshold_score: float,
    ) -> bool:
        """Check if at least one endpoint is in retained buses."""
        row = n.c[component].static.loc[idx]
        return row.bus0 in retained_buses or row.bus1 in retained_buses


class ScoreBasedStrategy:
    """Retain branch if its score is above threshold AND both endpoints exist."""

    def should_retain(
        self,
        n: Network,
        component: str,
        idx: str,
        retained_buses: pd.Index,
        branch_scores: pd.Series,
        threshold_score: float,
    ) -> bool:
        """Check if score is above threshold and both endpoints exist."""
        row = n.c[component].static.loc[idx]
        endpoints_exist = row.bus0 in retained_buses and row.bus1 in retained_buses
        return endpoints_exist and branch_scores[idx] >= threshold_score


BRANCH_STRATEGIES: dict[str, type] = {
    "endpoint_required": EndpointRequiredStrategy,
    "any_endpoint": AnyEndpointStrategy,
    "score_based": ScoreBasedStrategy,
}


# =============================================================================
# Helper Functions
# =============================================================================


def _get_threshold_score(scores: pd.Series, threshold: float) -> float:
    """Calculate the score threshold for retention."""
    if len(scores) == 0:
        return 0.0
    return float(np.percentile(scores, (1 - threshold) * 100))


def _copy_time_data(source: Network, target: Network) -> None:
    """Copy time-related data from source to target network."""
    target.set_snapshots(source.snapshots)
    target.snapshot_weightings = source.snapshot_weightings.copy()
    if not source.investment_periods.empty:
        target.set_investment_periods(source.investment_periods)
        target.investment_period_weightings = source.investment_period_weightings.copy()


def _copy_dynamic_data(
    source: Network,
    target: Network,
    retained_components: dict[str, pd.Index],
) -> None:
    """Copy dynamic (time-varying) data for retained components."""
    for c_name, retained in retained_components.items():
        if len(retained) == 0:
            continue

        c = source.c[c_name]
        for attr, df in c.dynamic.items():
            if not df.empty:
                cols_to_keep = df.columns.intersection(retained)
                if len(cols_to_keep) > 0:
                    target._import_series_from_df(df[cols_to_keep], c_name, attr)


def _add_components_to_network(
    source: Network,
    target: Network,
    components: list[str],
    retained_components: dict[str, pd.Index],
) -> None:
    """Add retained components to target network."""
    for component in components:
        retained = retained_components.get(component, pd.Index([]))
        if len(retained) > 0:
            static = source.c[component].static.loc[retained]
            target.add(component, static.index, **static)


def _initialize_scorer(
    scoring: str | ComponentScorer, seed: int | None
) -> ComponentScorer:
    """Initialize and return a scorer instance."""
    if isinstance(scoring, str):
        if scoring not in SCORING_STRATEGIES:
            msg = (
                f"Unknown scoring strategy: {scoring}. "
                f"Available: {list(SCORING_STRATEGIES.keys())}"
            )
            raise ValueError(msg)
        scorer_cls = SCORING_STRATEGIES[scoring]
        return scorer_cls(seed=seed) if scoring == "random" else scorer_cls()
    return scoring


def _initialize_branch_strategy(
    branch_strategy: str | BranchCullingStrategy,
) -> BranchCullingStrategy:
    """Initialize and return a branch culling strategy instance."""
    if isinstance(branch_strategy, str):
        if branch_strategy not in BRANCH_STRATEGIES:
            msg = f"Unknown branch strategy: {branch_strategy}"
            raise ValueError(msg)
        return BRANCH_STRATEGIES[branch_strategy]()
    return branch_strategy


# =============================================================================
# Main Culling Functions
# =============================================================================


def cull_network(
    n: Network,
    threshold: float,
    scoring: str | ComponentScorer = "capacity",
    branch_strategy: str | BranchCullingStrategy = "endpoint_required",
    with_time: bool = True,
    keep_carriers: bool = True,
    seed: int | None = None,
) -> CullingResult:
    """Cull network components based on threshold.

    Creates a simplified network by removing components below a score threshold,
    enabling deterministic approximation of historical network states.

    Parameters
    ----------
    n : Network
        The network to cull.
    threshold : float
        Value between 0.0 and 1.0. Components with scores in the top
        `threshold` fraction are retained.

        - threshold=0.0: Empty network (all removed)
        - threshold=1.0: Full network (all retained)
        - threshold=0.5: Retain top 50% of components by score
    scoring : str or ComponentScorer, default "capacity"
        Scoring strategy. Built-in options:

        - "capacity": Score by power/energy capacity (p_nom, s_nom, e_nom)
        - "build_year": Score by build year (older = higher score)
        - "capital_cost": Score by capital cost (higher cost = higher score)
        - "random": Random scores (requires seed for reproducibility)

        Or provide a custom ComponentScorer instance.
    branch_strategy : str or BranchCullingStrategy, default "endpoint_required"
        Strategy for handling branches when endpoints are culled:

        - "endpoint_required": Remove branch if either endpoint is culled
        - "any_endpoint": Keep branch if at least one endpoint is retained
        - "score_based": Branch has its own score threshold

        Or provide a custom BranchCullingStrategy instance.
    with_time : bool, default True
        Whether to include time-varying data in the result.
    keep_carriers : bool, default True
        Whether to keep Carrier components regardless of connected components.
    seed : int, optional
        Random seed for reproducibility when using random scoring.

    Returns
    -------
    CullingResult
        Dataclass containing:

        - n: The culled network
        - retained_buses: Index of retained buses
        - retained_components: Dict mapping component names to retained indices
        - component_scores: Dict mapping component names to their scores
        - threshold: The threshold value used

    Examples
    --------
    >>> # Get network at 50% of historical growth
    >>> result = n.cluster.cull(threshold=0.5, scoring="build_year")
    >>> historical_n = result.n

    >>> # Capacity-based culling with 80% retention
    >>> result = n.cluster.cull(0.8, scoring="capacity")

    """
    # Validate threshold
    if not 0.0 <= threshold <= 1.0:
        msg = f"threshold must be between 0.0 and 1.0, got {threshold}"
        raise ValueError(msg)

    # Handle edge case: empty network
    if threshold == 0.0:
        empty_n = n.__class__()
        if with_time:
            _copy_time_data(n, empty_n)
        return CullingResult(
            n=empty_n,
            retained_buses=pd.Index([]),
            retained_components={},
            component_scores={},
            threshold=threshold,
        )

    # Handle edge case: full network
    if threshold == 1.0:
        return _create_full_network_result(n, with_time, keep_carriers)

    # Initialize scorer and branch strategy
    scorer = _initialize_scorer(scoring, seed)
    branch_strat = _initialize_branch_strategy(branch_strategy)

    # Score and filter components
    component_scores: dict[str, pd.Series] = {}
    retained_components: dict[str, pd.Index] = {}

    # Score buses and determine which to retain
    bus_scores = scorer.score_buses(n)
    component_scores["Bus"] = bus_scores
    bus_threshold = _get_threshold_score(bus_scores, threshold)
    retained_buses = (
        bus_scores[bus_scores >= bus_threshold].index
        if len(bus_scores) > 0
        else pd.Index([])
    )
    retained_components["Bus"] = retained_buses

    # Score and filter one-port and branch components
    for component in list(n.one_port_components) + list(n.branch_components):
        static = n.c[component].static
        if len(static) == 0:
            retained_components[component] = pd.Index([])
            continue

        is_branch = component in n.branch_components
        scores = (
            scorer.score_branches(n, component)
            if is_branch
            else scorer.score_one_port(n, component)
        )
        component_scores[component] = scores
        comp_threshold = _get_threshold_score(scores, threshold)

        if is_branch:
            retained = [
                idx
                for idx in static.index
                if branch_strat.should_retain(
                    n, component, idx, retained_buses, scores, comp_threshold
                )
            ]
            retained_components[component] = pd.Index(retained)
        else:
            bus_mask = static["bus"].isin(retained_buses)
            score_mask = (
                scores >= comp_threshold
                if len(scores) > 0
                else pd.Series(True, index=static.index)
            )
            retained_components[component] = static.index[bus_mask & score_mask]

    # Build the culled network
    culled = _build_culled_network(n, retained_components, with_time, keep_carriers)

    return CullingResult(
        n=culled,
        retained_buses=retained_buses,
        retained_components=retained_components,
        component_scores=component_scores,
        threshold=threshold,
    )


def _create_full_network_result(
    n: Network, with_time: bool, keep_carriers: bool
) -> CullingResult:
    """Create a CullingResult for threshold=1.0 (full network)."""
    retained_components = {c.name: c.static.index.copy() for c in n.components}

    full_n = n.__class__()

    # Add buses
    buses_static = n.c.buses.static
    full_n.add("Bus", buses_static.index, **buses_static.assign(sub_network=""))

    # Add carriers
    if keep_carriers:
        full_n.add("Carrier", n.c.carriers.static.index, **n.c.carriers.static)

    # Add one-port and branch components
    _add_components_to_network(
        n, full_n, list(n.one_port_components), retained_components
    )
    _add_components_to_network(
        n, full_n, list(n.branch_components), retained_components
    )

    # Copy time data
    if with_time:
        _copy_time_data(n, full_n)
        _copy_dynamic_data(n, full_n, retained_components)

    # Copy network attributes
    for attr in ["name", "_crs"]:
        if hasattr(n, attr):
            setattr(full_n, attr, getattr(n, attr))

    return CullingResult(
        n=full_n,
        retained_buses=n.c.buses.static.index.copy(),
        retained_components=retained_components,
        component_scores={},
        threshold=1.0,
    )


def _build_culled_network(
    n: Network,
    retained_components: dict[str, pd.Index],
    with_time: bool,
    keep_carriers: bool,
) -> Network:
    """Build the culled network from retained components."""
    culled = n.__class__()

    # Add buses
    retained_buses = retained_components.get("Bus", pd.Index([]))
    if len(retained_buses) > 0:
        buses_static = n.c.buses.static.loc[retained_buses]
        culled.add("Bus", buses_static.index, **buses_static.assign(sub_network=""))

    # Add carriers
    if keep_carriers:
        culled.add("Carrier", n.c.carriers.static.index, **n.c.carriers.static)

    # Add one-port and branch components
    _add_components_to_network(
        n, culled, list(n.one_port_components), retained_components
    )
    _add_components_to_network(
        n, culled, list(n.branch_components), retained_components
    )

    # Handle time-varying data
    if with_time:
        _copy_time_data(n, culled)
        _copy_dynamic_data(n, culled, retained_components)

    # Copy network attributes
    for attr in ["name", "_crs"]:
        if hasattr(n, attr):
            setattr(culled, attr, getattr(n, attr))

    return culled


def generate_growth_sequence(
    n: Network,
    thresholds: Sequence[float] | None = None,
    n_frames: int = 20,
    **kwargs: Any,
) -> list[Any]:
    """Generate sequence of networks for animation.

    Creates a series of networks at different threshold levels, suitable
    for creating animations of network growth from empty to full.

    Parameters
    ----------
    n : Network
        The network to create growth sequence from.
    thresholds : Sequence[float], optional
        Explicit threshold values. If None, generates n_frames evenly spaced
        values from 0.0 to 1.0.
    n_frames : int, default 20
        Number of frames if thresholds not specified.
    **kwargs
        Additional arguments passed to cull_network.

    Returns
    -------
    list[Network]
        Sequence of networks from empty (threshold=0) to full (threshold=1).

    Examples
    --------
    >>> frames = generate_growth_sequence(n, n_frames=30, scoring="build_year")
    >>> # frames[0] is empty, frames[-1] is the full network

    """
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, n_frames)

    return [cull_network(n, t, **kwargs).n for t in thresholds]
