"""Group comparison over shared clusters, on synthetic tiles."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from tessera_nordic import paths
from tessera_nordic.config import RunConfig
from tessera_nordic.pipeline.aggregate import run_aggregate
from tessera_nordic.pipeline.cluster import run_cluster
from tessera_nordic.pipeline.compare import energy_distance, jsd, overlap, run_compare
from tessera_nordic.pipeline.merge import run_merge

from .conftest import FakeReader, make_source


def test_divergence_measures() -> None:
    p = np.array([10, 20, 30])
    assert jsd(p, p * 3) == pytest.approx(0.0, abs=1e-12)
    assert jsd(np.array([1, 0]), np.array([0, 1])) == pytest.approx(1.0)
    assert overlap(p, p) == pytest.approx(1.0)
    assert overlap(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(400, 3)), rng.normal(size=(400, 3))
    assert energy_distance(a, b) < energy_distance(a, b + 3)


def test_compare_two_groups(env_dirs, small_config: RunConfig, tmp_path: Path) -> None:
    gpkg = tmp_path / "groups.gpkg"
    gpd.GeoDataFrame(
        {"name": ["W", "E"]},
        geometry=[box(10.0, 63.0, 10.4, 64.0), box(10.4, 63.0, 11.0, 64.0)],
        crs="EPSG:4326",
    ).to_file(gpkg)
    config = RunConfig.model_validate(
        small_config.model_dump()
        | {
            "compare": {
                "groups": {"path": str(gpkg), "column": "name", "values": ["W", "E"]},
                "block_size": 3000,
                "n_bootstrap": 60,
                "energy_sample": 200,
                "mmd_sample": 150,
                "n_projections": 20,
                "c2st_model": "logistic",
                "n_folds": 3,
                "coverage_sample": 300,
                "within_reps": 1,
                "region_angles": 4,
            }
        }
    )
    run_dir = paths.new_run_dir(config.run_name)
    run_aggregate(config, run_dir, sources=[make_source(config, FakeReader())])
    run_merge(config, run_dir)
    run_cluster(config, run_dir)
    summary = pd.read_csv(run_compare(config, run_dir))

    out = run_dir / "compare"
    shares = pd.read_csv(out / "cluster_shares.csv")
    assert set(shares.group) == {"W", "E"}
    for (_, _), d in shares.groupby(["k", "group"]):
        assert d.share.sum() == pytest.approx(1.0)
        assert (d.share_ci_low <= d.share + 1e-12).all() and (
            d.share <= d.share_ci_high + 1e-12
        ).all()
    assert list(summary.k) == [2, 3]
    assert ((summary.jsd >= 0) & (summary.jsd <= 1)).all()
    assert (summary.jsd_ci_low <= summary.jsd_ci_high).all()
    assert {
        "jsd_within_W_median",
        "jsd_within_E_median",
        "jsd_between_halves_median",
        "n_clusters_shared",
    } <= set(summary.columns)
    groups = pd.read_parquet(out / "cell_groups.parquet")
    assert set(groups.group) <= {"W", "E", ""}
    assert (groups.group == "W").sum() > 20 and (groups.group == "E").sum() > 20
    dist = pd.read_csv(out / "distribution_summary.csv").set_index("comparison")
    assert {"W vs E", "within W (block halves)", "within E (block halves)"} <= set(dist.index)
    row = dist.loc["W vs E"]
    assert 0 <= row.c2st_auc <= 1 and 0 <= row.uncovered_a <= 1
    assert row.c2st_auc_ci_low <= row.c2st_auc_ci_high
    ref = pd.read_csv(out / "reference_splits.csv")
    assert set(ref.family) == {"pooled", "within W", "within E"}
    assert len(ref) == 12
    pct = pd.read_csv(out / "reference_percentiles.csv")
    assert pct.percentile.between(0, 100).all()
    scores = pd.read_parquet(out / "cell_scores.parquet")
    assert "p_E__W_vs_E" in scores and scores.cell_id.is_unique
    mix = pd.read_csv(out / "cluster_mix.csv")
    assert set(mix.k) == {2, 3}
    assert (mix.n_W + mix.n_E == mix.n_cells).all()
    assert (mix.mix_W + mix.mix_E).to_numpy() == pytest.approx(1.0)
    assert mix.mix_deviation.between(0, 1).all()
    for k, d in mix.groupby("k"):
        assert d.cluster.is_unique and set(d.cluster) == set(shares[shares.k == k].cluster)
        assert (d.expected_W.iloc[0] * d.n_cells.sum()) == pytest.approx(d.n_W.sum())
    for name in (
        "cluster_mix_k3.png",
        "shares_k3.png",
        "divergence_vs_k.png",
        "reference.png",
        "c2st_map.png",
        "coverage_map.png",
    ):
        assert (out / name).stat().st_size > 1000


def test_cluster_mix_by_hand() -> None:
    """Two groups of 30 and 70 cells; cluster 0 all A, cluster 1 proportional."""
    from tessera_nordic.pipeline.compare import cluster_mix

    shares = pd.DataFrame(
        {
            "k": [2, 2, 2, 2],
            "cluster": [0, 0, 1, 1],
            "group": ["A", "B", "A", "B"],
            "n_cells": [20, 0, 10, 70],
        }
    )
    mix = cluster_mix(shares, ["A", "B"]).set_index("cluster")
    assert mix.loc[0, "mix_A"] == pytest.approx(1.0)
    assert mix.loc[0, "expected_A"] == pytest.approx(0.3)
    assert mix.loc[0, "mix_deviation"] == pytest.approx(0.7)
    assert mix.loc[0, "majority"] == "A"
    assert mix.loc[1, "mix_A"] == pytest.approx(0.125)
    assert mix.loc[1, "lift_B"] == pytest.approx(0.875 / 0.7)


def test_compare_three_groups_without_reference_splits(
    env_dirs, small_config: RunConfig, tmp_path: Path
) -> None:
    """More than two groups, with the straight-line reference splits turned off."""
    gpkg = tmp_path / "groups.gpkg"
    gpd.GeoDataFrame(
        {"name": ["W", "M", "E"]},
        geometry=[
            box(10.0, 63.0, 10.37, 64.0),
            box(10.37, 63.0, 10.44, 64.0),
            box(10.44, 63.0, 11.0, 64.0),
        ],
        crs="EPSG:4326",
    ).to_file(gpkg)
    config = RunConfig.model_validate(
        small_config.model_dump()
        | {
            "compare": {
                "groups": {"path": str(gpkg), "column": "name", "values": ["W", "M", "E"]},
                "block_size": 3000,
                "n_bootstrap": 50,
                "energy_sample": 150,
                "mmd_sample": 100,
                "n_projections": 10,
                "c2st_model": "logistic",
                "n_folds": 3,
                "coverage_sample": 200,
                "within_reps": 1,
                "region_angles": 0,
            }
        }
    )
    run_dir = paths.new_run_dir(config.run_name)
    run_aggregate(config, run_dir, sources=[make_source(config, FakeReader())])
    run_merge(config, run_dir)
    run_cluster(config, run_dir)
    summary = pd.read_csv(run_compare(config, run_dir))
    assert len(summary) == 3 * 2  # three pairs, two k values

    out = run_dir / "compare"
    mix = pd.read_csv(out / "cluster_mix.csv")
    assert (mix.n_W + mix.n_M + mix.n_E == mix.n_cells).all()
    assert (mix.mix_W + mix.mix_M + mix.mix_E).to_numpy() == pytest.approx(1.0)
    dist = pd.read_csv(out / "distribution_summary.csv").set_index("comparison")
    assert {"W vs M", "W vs E", "M vs E"} <= set(dist.index)
    assert (out / "cluster_mix_k3.png").stat().st_size > 1000
