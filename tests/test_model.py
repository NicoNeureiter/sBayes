"""Tests for sbayes/model/model.py."""

import jax.numpy as jnp
import numpy as np
import numpyro
import pytest

from jax import random
from numpyro import handlers
from pydantic import ValidationError
from sbayes.load_data import CategoricalFeatures
from sbayes.model.model import Model, normalize, NO_GROUP

COST_BASED_GEO = {
    "type": "cost_based",
    "rate": 100_000.0,
    "probability_function": "exponential",
}

def test_clusters_must_be_a_single_int(data, config):
    config.model.clusters = [1, 2, 3]
    with pytest.raises(ValueError, match="single number of clusters"):
        Model(data, config.model)

def test_group_assignments_mark_objects_without_a_group(data, config):
    model = Model(data, config.model)
    assert model.group_assignments[0, 6] == NO_GROUP
    assert model._has_confounder_component[0, 6] == 0.0
    assert model._has_confounder_component[0, 0] == 1.0


def test_shapes_are_consistent(data, config):
    model = Model(data, config.model)
    assert model.shapes.n_objects == 7
    assert model.shapes.n_confounders == 2
    assert model.shapes.n_components == 3
    assert model.shapes.n_components_expanded == 4

def test_normalize():
    x = np.ones((2, 4))
    assert np.allclose(normalize(x), 0.25)
    assert np.allclose(normalize(x, axis=0), 0.5)

    # Rows are normalized independently
    x = np.array([[1.0, 3.0], [2.0, 2.0]])
    assert np.allclose(normalize(x), [[0.25, 0.75], [0.5, 0.5]])
    assert np.allclose(normalize(x).sum(axis=-1), 1.0)


def test_weights_for_an_object_outside_every_cluster(build_model):
    """An object fully in the no-cluster slot must not produce NaN weights.

    `has_component[CLUSTER_COMPONENT]` is then zero, so the cluster memberships are
    normalized by zero. The floor in `add_weights_prior` keeps that finite.
    """
    model = build_model()
    n_objects, n_clusters = model.shapes.n_objects, model.shapes.n_clusters

    clusters = jnp.full((n_objects, n_clusters), 1.0 / (n_clusters + 1))
    clusters = clusters.at[0].set(0.0)
    has_component = jnp.concatenate(
        [clusters.sum(axis=-1)[None, :], model._has_confounder_component], axis=0
    )

    weights = handlers.seed(model.add_weights_prior, random.PRNGKey(0))(
        clusters, has_component
    )
    assert jnp.isfinite(weights).all()


def test_weights_for_an_object_in_no_component(build_model):
    """The second floor holds even for a state `validate_confounders` rules out."""
    model = build_model()
    n_objects, n_clusters = model.shapes.n_objects, model.shapes.n_clusters

    clusters = jnp.zeros((n_objects, n_clusters))
    has_component = jnp.zeros((model.shapes.n_components, n_objects))

    weights = handlers.seed(model.add_weights_prior, random.PRNGKey(0))(
        clusters, has_component
    )
    assert jnp.isfinite(weights).all()

def test_get_model_traces(data, config):
    """Every feature type produces a likelihood site, with the expected shapes."""

    model = Model(data, config.model)
    with numpyro.handlers.seed(rng_seed=0):
        trace = numpyro.handlers.trace(model.get_model).get_trace()

    assert trace["w"]["value"].shape == (
        model.shapes.n_features, model.shapes.n_components
    )
    for partition in model.partitions:
        assert f"x_{partition.name}" in trace


@pytest.mark.parametrize("skeleton", ["complete_graph", "spectral", "diameter"])
def test_aggregated_distance_is_finite(build_model, skeleton):
    """Every implemented skeleton aggregates the cluster distances to a finite value."""
    model = build_model({
        "model": {"prior": {"geo": COST_BASED_GEO | {"skeleton": skeleton}}}
    })

    # A plausible fuzzy assignment of 7 objects to 2 clusters
    clusters = jnp.array([
        [0.9, 0.1], [0.8, 0.2], [0.7, 0.3],
        [0.2, 0.8], [0.1, 0.9], [0.3, 0.7], [0.5, 0.5],
    ])

    distance = model.prior.geo_prior.aggregated_distance(clusters)

    assert jnp.isfinite(distance).all()
    assert (distance >= 0).all()


@pytest.mark.parametrize("aggregation", ["sum", "mean", "sum_of_mean"])
def test_complete_graph_cost_matches_pairwise_sum(build_model, aggregation):
    """The bilinear form equals the explicit weighted sum over all pairs of objects."""
    model = build_model({
        "model": {"prior": {"geo": COST_BASED_GEO | {
            "skeleton": "complete_graph", "aggregation": aggregation,
        }}}
    })
    geo_prior = model.prior.geo_prior
    clusters = random.uniform(random.PRNGKey(0), (model.shapes.n_objects, 3))

    normed = clusters / clusters.sum(axis=0)
    a, b = {"sum": (clusters, clusters), "mean": (normed, normed),
            "sum_of_mean": (normed, clusters)}[aggregation]
    expected = jnp.einsum("ik,jk,ij->k", a, b, geo_prior.cost_matrix)

    assert jnp.allclose(geo_prior.complete_graph_cost(clusters), expected, rtol=1e-5)


def test_mst_skeleton_is_rejected(build_model):
    """The `mst` skeleton is not supported for fuzzy cluster assignments."""
    with pytest.raises(ValidationError, match="mst"):
        build_model({"model": {"prior": {"geo": COST_BASED_GEO | {"skeleton": "mst"}}}})


def test_generate_initial_params_writes_existing_sites(data, config):
    """The empirical initialization must write to sites that exist in the model.

    The categorical confounding effects are named after the confounder, so a mismatch
    here would silently add unused keys instead of initializing anything.
    """
    model = Model(data, config.model)
    init_params = model.generate_initial_params(random.PRNGKey(0))

    with numpyro.handlers.seed(rng_seed=0):
        trace = numpyro.handlers.trace(model.get_model).get_trace()

    for name in init_params:
        assert name in trace, f"{name} is not a site of the model"


def test_generate_initial_params_initializes_confounding_effects(data, config):
    """Categorical confounding effects are initialized from the observed state counts."""
    model = Model(data, config.model)
    init_params = model.generate_initial_params(random.PRNGKey(0))

    categorical = [p for p in model.partitions if isinstance(p, CategoricalFeatures)]
    assert categorical, "the test data must contain categorical features"

    for conf in model.confounders.values():
        for partition in categorical:
            name = f"conf_effect_{conf.name}_{partition.name}"
            assert name in init_params

            value = jnp.asarray(init_params[name])
            assert value.shape == (
                conf.n_groups, partition.n_features, partition.n_states
            )
            assert jnp.isfinite(value).all()
            # Each row is a probability vector over the states
            assert np.allclose(value.sum(axis=-1), 1.0)


def test_likelihood_noise_bounds_the_cost_of_an_observation(build_model):
    """With noise, every state has a probability of at least noise / n_states."""
    model = build_model({"model": {"likelihood_noise": 0.1}})
    with numpyro.handlers.seed(rng_seed=0):
        trace = numpyro.handlers.trace(model.get_model).get_trace()
    for partition in model.partitions:
        if isinstance(partition, CategoricalFeatures):
            probs = trace[f"x_{partition.name}"]["fn"].base_dist.probs
            assert jnp.all(probs >= 0.1 / partition.n_states - 1e-6)
            assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
