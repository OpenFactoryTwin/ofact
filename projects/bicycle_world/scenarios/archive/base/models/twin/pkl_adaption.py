import os

from ofact.planning_services.model_generation.static_state_model_generator import (
    StaticStateModelGenerator,
)
from ofact.twin.state_model.sales import Order
from ofact.settings import ROOT_PATH

# #### settings ####################################################################################################
mode = "SIMULATION"
# mode = "REAL_WORLD"
pickle_ = True

digital_twin_file_name = "base_general"
digital_twin_xlsx_path = os.path.join(ROOT_PATH, rf"{digital_twin_file_name}.xlsx")

digital_twin_pickle_path = os.path.join(ROOT_PATH, rf"{digital_twin_file_name}.pkl")
digital_twin_objects = StaticStateModelGenerator.from_pickle(
    digital_twin_pickle_path=digital_twin_pickle_path
)

digital_twin = digital_twin_objects.get_state_model()

digital_twin_file_name2 = "base_general1"
digital_twin_xlsx_path2 = os.path.join(ROOT_PATH, rf"{digital_twin_file_name2}.xlsx")

digital_twin_pickle_path2 = os.path.join(ROOT_PATH, rf"{digital_twin_file_name2}.pkl")
digital_twin_objects2 = StaticStateModelGenerator.from_pickle(
    digital_twin_pickle_path=digital_twin_pickle_path2
)

digital_twin2 = digital_twin_objects2.get_state_model()

digital_twin2.order_pool = []

new_orders = []
for order in digital_twin.order_pool:
    external_id_product_class = order.product_class.external_identifications[
        "static_model"
    ][0]
    product_class = digital_twin2.get_object_by_external_identification(
        "static_model", external_id_product_class, "EntityType"
    )
    external_id_features_requested = [
        feature.external_identifications["static_model"][0]
        for feature in order.features_requested
    ]
    features_requested = [
        digital_twin2.get_object_by_external_identification(
            "static_model", feature_str, "Feature"
        )
        for feature_str in external_id_features_requested
    ]
    customer = digital_twin2.customer_base[0]

    new_order = Order(
        product_class=product_class,
        features_requested=features_requested,
        customer=customer,
        order_date=order.order_date,
        delivery_date_planned=order.delivery_date_planned,
        delivery_date_actual=order.delivery_date_actual,
        features_completed=[],
        product=None,
        price=order.price,
        external_identifications=order.external_identifications,
    )

    new_orders.append(new_order)

digital_twin2.order_pool = new_orders

digital_twin_objects2.to_pickle()
# if not pickle_:  # ToDo: pickle_ is True in standard settings
