from typing import Tuple, List

from validation import ScenarioS1, ScenarioS2, ScenarioS3, generate_random_orders
from rt_interface import RoutingService
from classes import TransportOrder


def demo_online_planning(state_model) -> None:
    """
    Runs a minimal "online planning" demonstration.

    The demo:
      - Initializes a RoutingService from ScenarioS1.
      - Sorts all orders by available_from.
      - For each order:
          * aligns the order.start_time with the current routing time,
          * estimates ETA using a dry-run,
          * commits the order using the routing core if feasible,
          * advances the internal time to the order's finish time.

    This approximates how a digital twin could interact with the routing core:
      - new orders arriving step by step,
      - ETA queries before final commitment,
      - time progressing according to executed routes.
    """

    routing_service = RoutingService.from_state_model(state_model)
    shop_floor = routing_service.shop_floor
    simulation_max_time = routing_service.simulation_parameters.max_time

    orders = generate_random_orders(
        n=20,
        cells=shop_floor.cell_lookup,
        map_size=shop_floor.map_size,
        max_start_time=simulation_max_time - 10,
    )

    # Sort orders by the earliest availability time to simulate a streaming input
    orders_sorted: List[TransportOrder] = sorted(orders, key=lambda o: o.available_from)

    print("=== Online planning demo (ScenarioS1) ===\n")

    for order in orders_sorted:
        # ------------------------------------------------------------------
        # Align order start time with the current global time
        # (in a real DT, this would depend on the DT's own time management).
        # ------------------------------------------------------------------
        proposed_start = max(order.available_from, routing_service.current_time)
        order.start_time = proposed_start

        routing_service.update_current_time(proposed_start)

        print(
            f"[ORDER {order.id}] Attempting online planning at t={routing_service.current_time}..."
        )

        # ------------------------------------------------------------------
        # Step 1: ETA estimation (dry run, no state changes)
        # ------------------------------------------------------------------
        eta_info = routing_service.estimate_order_eta(order)

        if not eta_info["feasible"]:
            print(f"  - ETA estimation: infeasible under current conditions.")
            # In a real DT integration, logic could be added here to:
            #   - postpone the order,
            #   - change priority,
            #   - or try again later.
            continue

        print(
            f"  - ETA estimation: feasible, "
            f"duration={eta_info['duration']}, eta={eta_info['eta']}"
        )

        # ------------------------------------------------------------------
        # Step 2: Commit the order (single-order scheduling core)
        # ------------------------------------------------------------------
        ok = routing_service.schedule_order(order)

        if not ok:
            print("  - Commit failed unexpectedly, although ETA was feasible.")
            # This should not normally happen, because ETA uses the same
            # single-order core on a copy of the state.
            continue

        print(
            f"  - Order committed successfully. "
            f"finished_at={order.finished_at}, delay={order.delay}"
        )

        # ------------------------------------------------------------------
        # Step 3: Advance internal time to the end of this order
        # ------------------------------------------------------------------
        routing_service.update_current_time(order.finished_at)
        print(f"  - Routing time advanced to t={routing_service.current_time}\n")

    print("=== Demo finished ===")


if __name__ == "__main__":
    from ofact.planning_services.model_generation.persistence import (
        get_state_model_file_path,
    )
    from ofact.twin.repository_services.persistence import deserialize_state_model
    from projects.bicycle_world.settings import PROJECT_PATH

    def create_state_model(state_model_file_name, order_amount):
        file_types = ["xlsx", "pkl"]
        file_type = file_types[1]

        if file_type == "xlsx":
            deserialization_required = True
        else:
            deserialization_required = False

        state_model_file_name = f"{state_model_file_name}.{file_type}"
        state_model_file_path = get_state_model_file_path(
            project_path=PROJECT_PATH,
            state_model_file_name=state_model_file_name,
            path_to_model="scenarios/current/models/state/",
        )

        state_model = deserialize_state_model(
            state_model_file_path,
            persistence_format=file_type,
            deserialization_required=deserialization_required,
        )
        return state_model

    order_amount = 20
    state_model = create_state_model("bicycle_factory", order_amount)

    demo_online_planning(state_model)
