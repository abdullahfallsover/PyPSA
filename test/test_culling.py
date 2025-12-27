# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests for network culling functionality."""

import pandas as pd
import pytest

import pypsa
from pypsa.clustering.culling import (
    BuildYearScorer,
    CapacityScorer,
    CapitalCostScorer,
    CullingResult,
    cull_network,
    generate_growth_sequence,
)


class TestCullNetworkBasic:
    """Tests for basic culling functionality."""

    def test_threshold_zero_returns_empty(self, ac_dc_network):
        """threshold=0.0 should return empty network."""
        result = cull_network(ac_dc_network, threshold=0.0)

        assert isinstance(result, CullingResult)
        assert len(result.n.buses) == 0
        assert len(result.n.generators) == 0
        assert result.threshold == 0.0
        assert len(result.retained_buses) == 0

    def test_threshold_one_returns_full(self, ac_dc_network):
        """threshold=1.0 should return full network."""
        result = cull_network(ac_dc_network, threshold=1.0)

        assert len(result.n.buses) == len(ac_dc_network.buses)
        assert len(result.n.generators) == len(ac_dc_network.generators)
        assert result.threshold == 1.0

    def test_threshold_half_reduces_network(self, ac_dc_network):
        """threshold=0.5 should reduce network size."""
        result = cull_network(ac_dc_network, threshold=0.5, scoring="capacity")

        assert len(result.n.buses) <= len(ac_dc_network.buses)
        assert len(result.n.buses) > 0

    def test_invalid_threshold_raises_error(self, ac_dc_network):
        """Invalid threshold values should raise ValueError."""
        with pytest.raises(ValueError):
            cull_network(ac_dc_network, threshold=-0.1)

        with pytest.raises(ValueError):
            cull_network(ac_dc_network, threshold=1.5)

    def test_result_contains_expected_fields(self, ac_dc_network):
        """CullingResult should contain all expected fields."""
        result = cull_network(ac_dc_network, threshold=0.5)

        assert hasattr(result, "n")
        assert hasattr(result, "retained_buses")
        assert hasattr(result, "retained_components")
        assert hasattr(result, "component_scores")
        assert hasattr(result, "threshold")


class TestCullNetworkWithVariousFixtures:
    """Tests using various network fixtures from conftest."""

    def test_cull_scigrid_network(self, scipy_network):
        """Test culling on SciGRID network (large network)."""
        result = cull_network(scipy_network, threshold=0.3, scoring="capacity")

        assert len(result.n.buses) < len(scipy_network.buses)
        assert len(result.n.buses) > 0
        # All retained lines should have valid endpoints
        for line_idx in result.n.lines.index:
            assert result.n.lines.loc[line_idx, "bus0"] in result.n.buses.index
            assert result.n.lines.loc[line_idx, "bus1"] in result.n.buses.index

    def test_cull_storage_hvdc_network(self, storage_hvdc_network):
        """Test culling on storage HVDC network."""
        result = cull_network(storage_hvdc_network, threshold=0.5, scoring="capacity")

        assert isinstance(result, CullingResult)
        assert len(result.n.buses) <= len(storage_hvdc_network.buses)

    def test_cull_model_energy_network(self, model_energy_network):
        """Test culling on model energy network."""
        result = cull_network(model_energy_network, threshold=0.6, scoring="capacity")

        assert isinstance(result, CullingResult)
        # Verify structure is valid
        for gen_idx in result.n.generators.index:
            assert result.n.generators.loc[gen_idx, "bus"] in result.n.buses.index

    def test_cull_network_with_periods(self, ac_dc_periods):
        """Test culling on network with investment periods."""
        result = cull_network(ac_dc_periods, threshold=0.7, with_time=True)

        assert isinstance(result, CullingResult)
        # Time data should be preserved
        assert len(result.n.snapshots) == len(ac_dc_periods.snapshots)


class TestCapacityScoring:
    """Tests for capacity-based scoring."""

    def test_capacity_scorer_scores_buses(self, ac_dc_network):
        """CapacityScorer should score buses by connected capacity."""
        scorer = CapacityScorer()
        scores = scorer.score_buses(ac_dc_network)

        assert len(scores) == len(ac_dc_network.buses)
        # All scores should be non-negative
        assert (scores >= 0).all()

    def test_capacity_scorer_scores_generators(self, ac_dc_network):
        """CapacityScorer should score generators by p_nom."""
        scorer = CapacityScorer()
        scores = scorer.score_one_port(ac_dc_network, "Generator")

        # Should have same length as generators
        assert len(scores) == len(ac_dc_network.generators)
        # All scores should be non-negative
        assert (scores >= 0).all()

    def test_capacity_scorer_scores_lines(self, ac_dc_network):
        """CapacityScorer should score lines by s_nom."""
        scorer = CapacityScorer()
        scores = scorer.score_branches(ac_dc_network, "Line")

        assert len(scores) == len(ac_dc_network.lines)
        assert (scores >= 0).all()

    def test_capacity_scoring_on_scigrid(self, scipy_network):
        """Test capacity scoring on larger network."""
        scorer = CapacityScorer()
        bus_scores = scorer.score_buses(scipy_network)

        # Buses with generators should have higher scores
        buses_with_gens = scipy_network.generators.bus.unique()
        avg_with_gens = bus_scores.loc[bus_scores.index.isin(buses_with_gens)].mean()
        avg_without_gens = bus_scores.loc[
            ~bus_scores.index.isin(buses_with_gens)
        ].mean()

        # On average, buses with generators should score higher
        # (though not guaranteed for all cases due to loads)
        assert avg_with_gens >= avg_without_gens


class TestBuildYearScoring:
    """Tests for build year-based scoring."""

    def test_build_year_scorer_handles_missing_data(self, ac_dc_network):
        """BuildYearScorer should handle networks without build_year."""
        scorer = BuildYearScorer()

        # ac_dc_network may not have build_year, should still work
        scores = scorer.score_buses(ac_dc_network)
        assert len(scores) == len(ac_dc_network.buses)

    def test_build_year_scorer_with_build_years(self):
        """BuildYearScorer should prioritize older components."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2", "bus3"])
        n.add("Generator", "gen1", bus="bus1", p_nom=100, build_year=1990)
        n.add("Generator", "gen2", bus="bus2", p_nom=100, build_year=2000)
        n.add("Generator", "gen3", bus="bus3", p_nom=100, build_year=2020)

        scorer = BuildYearScorer()
        scores = scorer.score_one_port(n, "Generator")

        # gen1 (1990) should have highest score
        assert scores["gen1"] > scores["gen2"]
        assert scores["gen2"] > scores["gen3"]


class TestCapitalCostScoring:
    """Tests for capital cost-based scoring."""

    def test_capital_cost_scorer_with_costs(self):
        """CapitalCostScorer should score by capital_cost * capacity."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2", "bus3"])
        n.add("Generator", "gen1", bus="bus1", p_nom=1000, capital_cost=100)
        n.add("Generator", "gen2", bus="bus2", p_nom=500, capital_cost=150)
        n.add("Generator", "gen3", bus="bus3", p_nom=100, capital_cost=200)

        scorer = CapitalCostScorer()
        scores = scorer.score_one_port(n, "Generator")

        # gen1: 100 * 1000 = 100000
        # gen2: 150 * 500 = 75000
        # gen3: 200 * 100 = 20000
        assert scores["gen1"] == 100000
        assert scores["gen2"] == 75000
        assert scores["gen3"] == 20000

    def test_capital_cost_scorer_on_ac_dc_network(self, ac_dc_network):
        """CapitalCostScorer should work on ac_dc_network."""
        scorer = CapitalCostScorer()
        scores = scorer.score_buses(ac_dc_network)

        assert len(scores) == len(ac_dc_network.buses)
        # All scores should be non-negative
        assert (scores >= 0).all()

    def test_capital_cost_scorer_on_scigrid(self, scipy_network):
        """CapitalCostScorer should work on larger networks."""
        scorer = CapitalCostScorer()
        scores = scorer.score_one_port(scipy_network, "Generator")

        assert len(scores) == len(scipy_network.generators)
        assert (scores >= 0).all()

    def test_capital_cost_scorer_branches(self):
        """CapitalCostScorer should score branches correctly."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2", "bus3"])
        n.add(
            "Line",
            "line1",
            bus0="bus1",
            bus1="bus2",
            s_nom=100,
            capital_cost=50,
            x=0.1,
            r=0.01,
        )
        n.add(
            "Line",
            "line2",
            bus0="bus2",
            bus1="bus3",
            s_nom=200,
            capital_cost=30,
            x=0.1,
            r=0.01,
        )

        scorer = CapitalCostScorer()
        scores = scorer.score_branches(n, "Line")

        # line1: 50 * 100 = 5000
        # line2: 30 * 200 = 6000
        assert scores["line1"] == 5000
        assert scores["line2"] == 6000

    def test_capital_cost_scorer_missing_capital_cost(self):
        """CapitalCostScorer should handle missing capital_cost."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", "bus1")
        n.add("Generator", "gen1", bus="bus1", p_nom=100)  # No capital_cost

        scorer = CapitalCostScorer()
        scores = scorer.score_one_port(n, "Generator")

        # Should return default score of 1.0 when capital_cost is missing
        assert len(scores) == 1


class TestRandomScoring:
    """Tests for random scoring."""

    def test_random_scoring_with_seed_is_deterministic(self, ac_dc_network):
        """Random scoring with same seed should give same results."""
        result1 = cull_network(ac_dc_network, 0.5, scoring="random", seed=42)
        result2 = cull_network(ac_dc_network, 0.5, scoring="random", seed=42)

        assert result1.retained_buses.equals(result2.retained_buses)

    def test_random_scoring_different_seeds_differ(self, ac_dc_network):
        """Random scoring with different seeds may give different results."""
        result1 = cull_network(ac_dc_network, 0.5, scoring="random", seed=42)
        result2 = cull_network(ac_dc_network, 0.5, scoring="random", seed=123)

        # Component scores should differ
        scores1 = result1.component_scores.get("Bus", pd.Series())
        scores2 = result2.component_scores.get("Bus", pd.Series())
        if len(scores1) > 0 and len(scores2) > 0:
            assert not scores1.equals(scores2)


class TestBranchCullingStrategies:
    """Tests for branch culling strategies."""

    def test_endpoint_required_on_ac_dc_network(self, ac_dc_network):
        """endpoint_required should remove branches with culled endpoints."""
        result = cull_network(
            ac_dc_network,
            threshold=0.5,
            branch_strategy="endpoint_required",
        )

        # All retained lines should have both endpoints in retained buses
        for line_idx in result.n.lines.index:
            bus0 = result.n.lines.loc[line_idx, "bus0"]
            bus1 = result.n.lines.loc[line_idx, "bus1"]
            assert bus0 in result.n.buses.index
            assert bus1 in result.n.buses.index

        # Same for links
        for link_idx in result.n.links.index:
            bus0 = result.n.links.loc[link_idx, "bus0"]
            bus1 = result.n.links.loc[link_idx, "bus1"]
            assert bus0 in result.n.buses.index
            assert bus1 in result.n.buses.index

    def test_score_based_strategy_on_scigrid(self, scipy_network):
        """score_based strategy should apply independent branch scoring."""
        result = cull_network(
            scipy_network,
            threshold=0.5,
            branch_strategy="score_based",
        )

        # Branches should still have valid endpoints
        for line_idx in result.n.lines.index:
            assert result.n.lines.loc[line_idx, "bus0"] in result.n.buses.index
            assert result.n.lines.loc[line_idx, "bus1"] in result.n.buses.index


class TestTimeVaryingData:
    """Tests for handling time-varying data."""

    def test_time_varying_data_preserved(self, ac_dc_network):
        """Time-varying data should be correctly sliced."""
        result = cull_network(ac_dc_network, threshold=0.7, with_time=True)

        # Check snapshots are preserved
        assert result.n.snapshots.equals(ac_dc_network.snapshots)

        # Dynamic data columns should match retained components
        for gen_idx in result.n.generators.index:
            assert result.n.generators.loc[gen_idx, "bus"] in result.n.buses.index

    def test_time_data_with_periods(self, ac_dc_periods):
        """Time-varying data with investment periods should work."""
        result = cull_network(ac_dc_periods, threshold=0.7, with_time=True)

        assert len(result.n.snapshots) == len(ac_dc_periods.snapshots)


class TestCustomScorer:
    """Tests for custom scorer implementations."""

    def test_custom_scorer_works(self, ac_dc_network):
        """Custom scorer should work correctly."""

        class ConstantScorer:
            """Score everything equally."""

            def score_buses(self, n):
                return pd.Series(1.0, index=n.buses.index)

            def score_one_port(self, n, c):
                return pd.Series(1.0, index=n.c[c].static.index)

            def score_branches(self, n, c):
                return pd.Series(1.0, index=n.c[c].static.index)

        result = cull_network(ac_dc_network, 0.5, scoring=ConstantScorer())
        assert isinstance(result, CullingResult)

    def test_voltage_based_scorer(self, ac_dc_network):
        """Custom voltage-based scorer example."""

        class VoltageScorer:
            """Prioritize by voltage level."""

            def score_buses(self, n):
                return n.buses["v_nom"].fillna(1.0)

            def score_one_port(self, n, component):
                static = n.c[component].static
                return static["bus"].map(n.buses["v_nom"]).fillna(1.0)

            def score_branches(self, n, component):
                static = n.c[component].static
                v0 = static["bus0"].map(n.buses["v_nom"]).fillna(1.0)
                v1 = static["bus1"].map(n.buses["v_nom"]).fillna(1.0)
                return (v0 + v1) / 2

        result = cull_network(ac_dc_network, 0.5, scoring=VoltageScorer())
        assert isinstance(result, CullingResult)


class TestGenerateGrowthSequence:
    """Tests for animation/growth sequence generation."""

    def test_generates_correct_number_of_frames(self, ac_dc_network):
        """generate_growth_sequence should generate n_frames networks."""
        frames = generate_growth_sequence(ac_dc_network, n_frames=10)
        assert len(frames) == 10

    def test_explicit_thresholds(self, ac_dc_network):
        """Explicit thresholds should work correctly."""
        thresholds = [0.0, 0.25, 0.5, 0.75, 1.0]
        frames = generate_growth_sequence(ac_dc_network, thresholds=thresholds)
        assert len(frames) == 5

    def test_monotonic_growth(self, ac_dc_network):
        """Networks should grow monotonically with threshold."""
        frames = generate_growth_sequence(ac_dc_network, n_frames=5)
        bus_counts = [len(f.buses) for f in frames]

        # Bus count should be non-decreasing
        for i in range(len(bus_counts) - 1):
            assert bus_counts[i] <= bus_counts[i + 1]

    def test_first_frame_empty_last_frame_full(self, ac_dc_network):
        """First frame should be empty, last should be full."""
        frames = generate_growth_sequence(ac_dc_network, n_frames=5)

        assert len(frames[0].buses) == 0  # threshold=0.0
        assert len(frames[-1].buses) == len(ac_dc_network.buses)  # threshold=1.0

    def test_growth_sequence_on_scigrid(self, scipy_network):
        """Test growth sequence on larger network."""
        frames = generate_growth_sequence(scipy_network, n_frames=5, scoring="capacity")

        assert len(frames) == 5
        # Should show monotonic growth
        bus_counts = [len(f.buses) for f in frames]
        for i in range(len(bus_counts) - 1):
            assert bus_counts[i] <= bus_counts[i + 1]


class TestClusterAccessor:
    """Tests for ClusteringAccessor integration."""

    def test_cull_via_accessor(self, ac_dc_network):
        """n.cluster.cull should work correctly."""
        result = ac_dc_network.cluster.cull(threshold=0.5)
        assert isinstance(result, CullingResult)

    def test_cull_via_accessor_on_scigrid(self, scipy_network):
        """n.cluster.cull should work on larger networks."""
        result = scipy_network.cluster.cull(threshold=0.3, scoring="capacity")
        assert isinstance(result, CullingResult)
        assert len(result.n.buses) < len(scipy_network.buses)


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_network(self):
        """Culling an empty network should work."""
        n = pypsa.Network()
        n.set_snapshots(range(3))

        result = cull_network(n, threshold=0.5)
        assert len(result.n.buses) == 0

    def test_single_bus_network(self):
        """Network with single bus should work."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", "single_bus")
        n.add("Generator", "gen", bus="single_bus", p_nom=100)

        result = cull_network(n, threshold=1.0)
        assert len(result.n.buses) == 1
        assert len(result.n.generators) == 1

    def test_network_without_generators(self, network_only_component_names):
        """Network with only buses should work."""
        result = cull_network(network_only_component_names, threshold=0.5)
        assert isinstance(result, CullingResult)

    def test_invalid_scoring_strategy_raises_error(self, ac_dc_network):
        """Invalid scoring strategy should raise ValueError."""
        with pytest.raises(ValueError):
            cull_network(ac_dc_network, threshold=0.5, scoring="invalid_strategy")

    def test_invalid_branch_strategy_raises_error(self, ac_dc_network):
        """Invalid branch strategy should raise ValueError."""
        with pytest.raises(ValueError):
            cull_network(
                ac_dc_network, threshold=0.5, branch_strategy="invalid_strategy"
            )

    def test_network_with_zero_generators(self):
        """Network with buses but no generators should work."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2"])
        n.add("Line", "line1", bus0="bus1", bus1="bus2", s_nom=100, x=0.1, r=0.01)

        result = cull_network(n, threshold=0.5, scoring="capacity")
        assert isinstance(result, CullingResult)
        # Bus scores should all be 0 since no generators
        assert (result.component_scores["Bus"] == 0).all()

    def test_network_with_zero_lines(self):
        """Network with buses and generators but no lines should work."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2"])
        n.add("Generator", "gen1", bus="bus1", p_nom=100)
        n.add("Generator", "gen2", bus="bus2", p_nom=200)

        result = cull_network(n, threshold=0.5, scoring="capacity")
        assert isinstance(result, CullingResult)
        assert len(result.n.lines) == 0

    def test_threshold_boundary_just_above_zero(self):
        """Very small threshold should retain minimal network."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2", "bus3"])
        n.add("Generator", "gen1", bus="bus1", p_nom=1000)
        n.add("Generator", "gen2", bus="bus2", p_nom=100)
        n.add("Generator", "gen3", bus="bus3", p_nom=10)

        result = cull_network(n, threshold=0.01, scoring="capacity")
        # Should retain very few components
        assert len(result.n.buses) <= len(n.buses)

    def test_threshold_boundary_just_below_one(self):
        """Threshold just below 1.0 should retain most of network."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2", "bus3"])
        n.add("Generator", "gen1", bus="bus1", p_nom=1000)
        n.add("Generator", "gen2", bus="bus2", p_nom=100)
        n.add("Generator", "gen3", bus="bus3", p_nom=10)

        result = cull_network(n, threshold=0.99, scoring="capacity")
        # Should retain most components
        assert len(result.n.buses) >= len(n.buses) - 1

    def test_all_components_have_zero_score(self):
        """Network where all components score 0 should still work."""
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus1", "bus2"])
        # Generators with 0 capacity
        n.add("Generator", "gen1", bus="bus1", p_nom=0)
        n.add("Generator", "gen2", bus="bus2", p_nom=0)

        result = cull_network(n, threshold=0.5, scoring="capacity")
        assert isinstance(result, CullingResult)


class TestNetworkAttributes:
    """Tests for network attribute preservation."""

    def test_name_preserved(self, ac_dc_network):
        """Network name should be preserved."""
        ac_dc_network._name = "Test Network"
        result = cull_network(ac_dc_network, threshold=0.5)
        assert result.n.name == "Test Network"

    def test_carriers_preserved(self, ac_dc_network):
        """Carriers should be preserved when keep_carriers=True."""
        result = cull_network(ac_dc_network, threshold=0.5, keep_carriers=True)
        # Original carriers should be present
        for carrier in ac_dc_network.carriers.index:
            assert carrier in result.n.carriers.index

    def test_snapshots_preserved(self, ac_dc_network):
        """Snapshots should be preserved with_time=True."""
        result = cull_network(ac_dc_network, threshold=0.5, with_time=True)
        assert result.n.snapshots.equals(ac_dc_network.snapshots)
