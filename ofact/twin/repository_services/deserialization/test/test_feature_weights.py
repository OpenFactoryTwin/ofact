# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026
# This file was developed with AI assistance.
"""This file tests the normalisation of the Feature selection weights (T-0202).

Usage example:
    pytest -q ofact/twin/repository_services/deserialization/test/test_feature_weights.py
"""

import random
from collections import Counter
from pathlib import Path

import pytest

from ofact.twin.repository_services.deserialization.order_types import OrderType
from ofact.twin.repository_services.deserialization.static_state_model import (
    update_feature_weights,
)
from ofact.twin.state_model.entities import EntityType
from ofact.twin.state_model.probabilities import SingleValueDistribution
from ofact.twin.state_model.sales import Feature, FeatureCluster


_FACTORY = (
    Path(__file__).resolve().parents[5]
    / "projects/t_shirt/models/state/t_shirt_factory_depth_of_value_creation.xlsx"
)


def _features(weights: dict[str, float], cluster: FeatureCluster) -> list[Feature]:
    return [
        Feature(
            name=name,
            feature_cluster=cluster,
            selection_probability_distribution=SingleValueDistribution(weight),
        )
        for name, weight in weights.items()
    ]


def _shares(features: list[Feature]) -> dict[str, float]:
    return {f.name: f.selection_probability_distribution.value for f in features}


@pytest.fixture
def clusters():
    product_class = EntityType(name="t_shirt_et")
    return (
        FeatureCluster(name="print", product_class=product_class),
        FeatureCluster(name="delivery", product_class=product_class),
    )


def test_weights_of_a_cluster_normalise_to_their_shares(clusters):
    features = _features({"basic": 30, "detailed": 70}, clusters[0])
    update_feature_weights(features, OrderType.PRODUCT_CONFIGURATOR)
    assert _shares(features) == pytest.approx({"basic": 0.3, "detailed": 0.7})


def test_normalisation_does_not_depend_on_the_feature_order(clusters):
    features = _features({"detailed": 70, "basic": 30}, clusters[0])
    update_feature_weights(features, OrderType.PRODUCT_CONFIGURATOR)
    assert _shares(features) == pytest.approx({"basic": 0.3, "detailed": 0.7})


def test_clusters_are_normalised_independently(clusters):
    prints = _features({"basic": 2, "detailed": 1}, clusters[0])
    deliveries = _features({"customer_delivery": 1}, clusters[1])
    update_feature_weights(
        [prints[0], deliveries[0], prints[1]], OrderType.PRODUCT_CONFIGURATOR
    )
    assert _shares(prints) == pytest.approx({"basic": 2 / 3, "detailed": 1 / 3})
    assert _shares(deliveries) == pytest.approx({"customer_delivery": 1.0})


def test_shopping_basket_weights_stay_untouched(clusters):
    features = _features({"basic": 30, "detailed": 70}, clusters[0])
    update_feature_weights(features, OrderType.SHOPPING_BASKET)
    assert _shares(features) == {"basic": 30, "detailed": 70}


def test_generated_orders_follow_the_feature_weights():
    from ofact.planning_services.model_generation.persistence import (
        deserialize_state_model,
    )

    random.seed(42)
    state_model = deserialize_state_model(
        _FACTORY,
        persistence_format="xlsx",
        state_model_generation_settings={
            "customer_generation_from_excel": True,
            "customer_amount": 5,
            "order_amount": 200,
            "order_type": OrderType.PRODUCT_CONFIGURATOR,
        },
        deserialization_required=True,
    )
    prints = Counter(
        feature.name
        for order in state_model.get_orders()
        for feature in order.features_requested
        if "print" in feature.name
    )
    # basic_print_f : detailed_print_f = 2 : 1 in the Sales sheet
    assert 0.6 <= prints["basic printed t shirt"] / 200 <= 0.74
