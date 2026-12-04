import os
import platform
from pathlib import Path
import nest_asyncio
from datetime import datetime

nest_asyncio.apply()

from ofact.planning_services.scenario_generation.genetic_optimizer import (
    ResourceAvailabilityGeneticAlgorithmOptimizer,
)
from ofact.planning_services.model_generation.persistence import (
    deserialize_state_model,
    get_state_model_file_path,
)
from ofact.twin.repository_services.deserialization.order_types import OrderType

from projects.bicycle_world.twin.agent_control.simulate import (
    SimulationStarterBicycleWorld,
)
from projects.bicycle_world.settings import (
    PROJECT_PATH,
    XMPP_SERVER_IP_ADDRESS,
    XMPP_SERVER_REST_API_PORT,
    XMPP_SERVER_SHARED_SECRET,
    XMPP_SERVER_REST_API_USERS_ENDPOINT,
)

print(f"Project Path: {PROJECT_PATH}")
print(f"Current working directory: {os.getcwd()}")
print(f"Platform name: {platform.system()}")


def normalize_port(port_like) -> str:
    """Return a string port that always starts with ':' (e.g. ':9090')."""
    s = str(port_like).strip()
    if not s.startswith(":"):
        if s.isdigit() or ":" not in s:
            s = ":" + s
    return s


def _get_state_model(digital_twin_file_name, file_type, order_amount):
    state_model_file_path = get_state_model_file_path(
        project_path=PROJECT_PATH,
        state_model_file_name=digital_twin_file_name,
        path_to_model="scenarios/optimization/models/state/",
    )
    state_model_generation_settings = {
        "order_generation_from_excel": False,
        "customer_generation_from_excel": False,
        "customer_amount": 5,
        "order_amount": order_amount,
        "order_type": OrderType.PRODUCT_CONFIGURATOR,
    }

    deserialization_required = True if file_type == "xlsx" else False

    state_model = deserialize_state_model(
        state_model_file_path,
        state_model_generation_settings=state_model_generation_settings,
        persistence_format=file_type,
        deserialization_required=deserialization_required,
    )

    return state_model


def update_delivery_dates(state_model, delivery_dates):
    orders = sorted(state_model.get_orders(), key=lambda o: o.identification)
    if len(orders) != len(delivery_dates):
        print("Warning: Number of delivery dates does not match number of orders.")
        return

    for order, new_delivery_date in zip(orders, delivery_dates):
        print(
            f"Updating order {order.identification} delivery date from {order.delivery_date_planned} to {new_delivery_date}"
        )
        order.delivery_date_planned = new_delivery_date


if __name__ == "__main__":
    try:
        import multiprocessing as mp

        mp.freeze_support()
    except Exception:
        pass

    file_types = ["xlsx", "pkl"]
    file_type = file_types[1]

    digital_twin_file_name = f"base_wo_material_supply.{file_type}"
    state_model = _get_state_model(digital_twin_file_name, file_type, order_amount=20)

    delivery_dates = [
        datetime(2025, 7, 4, 11, 0, 0),
        datetime(2025, 7, 4, 11, 0, 0),
        datetime(2025, 7, 4, 11, 0, 0),
        datetime(2025, 7, 4, 11, 0, 0),
        datetime(2025, 7, 4, 12, 0, 0),
        datetime(2025, 7, 4, 12, 0, 0),
        datetime(2025, 7, 4, 13, 0, 0),
        datetime(2025, 7, 4, 13, 0, 0),
        datetime(2025, 7, 4, 13, 0, 0),
        datetime(2025, 7, 4, 13, 0, 0),
        datetime(2025, 7, 4, 15, 0, 0),
        datetime(2025, 7, 4, 15, 0, 0),
        datetime(2025, 7, 4, 15, 0, 0),
        datetime(2025, 7, 4, 15, 0, 0),
        datetime(2025, 7, 4, 15, 0, 0),
        datetime(2025, 7, 4, 17, 0, 0),
        datetime(2025, 7, 4, 17, 0, 0),
        datetime(2025, 7, 4, 17, 0, 0),
        datetime(2025, 7, 4, 17, 0, 0),
        datetime(2025, 7, 4, 17, 0, 0),
    ]

    update_delivery_dates(state_model, delivery_dates)

    # Normalize port for sequential runs too
    port_str = normalize_port(XMPP_SERVER_REST_API_PORT)

    simulation_starter = SimulationStarterBicycleWorld(
        project_path=PROJECT_PATH,
        path_to_models="/scenarios/optimization/",
        xmpp_server_ip_address=XMPP_SERVER_IP_ADDRESS,
        xmpp_server_rest_api_port=port_str,  # <-- must be string with leading ':'
        xmpp_server_shared_secret=XMPP_SERVER_SHARED_SECRET,
        xmpp_server_rest_api_users_endpoint=XMPP_SERVER_REST_API_USERS_ENDPOINT,
    )

    simulation_start_time = max(
        [order.order_date for order in state_model.get_orders()]
    )

    result_path = Path(
        PROJECT_PATH, "scenarios/optimization/results/six_orders_genetic.pkl"
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)

    initial_schedule_path = Path(
        PROJECT_PATH,
        "scenarios/optimization/models/resource/initial_schedule_dynamic.xlsx",
    )

    agents_file_name = "base_wo_material_supply_6.xlsx"
    agents_file_path = Path(
        str(PROJECT_PATH) + f"/scenarios/optimization/models/agents/{agents_file_name}"
    )
    scenario_settings = {}

    base_model_file_path = get_state_model_file_path(
        project_path=PROJECT_PATH,
        state_model_file_name=digital_twin_file_name,
        path_to_model="scenarios/optimization/models/state/",
    )

    sim_config = {
        "project_path": str(PROJECT_PATH),
        "path_to_models": "/scenarios/optimization/",
        "xmpp_server_ip_address": XMPP_SERVER_IP_ADDRESS,
        "xmpp_server_rest_api_port": port_str,  # <-- already normalized
        "xmpp_server_shared_secret": XMPP_SERVER_SHARED_SECRET,
        "xmpp_server_rest_api_users_endpoint": XMPP_SERVER_REST_API_USERS_ENDPOINT,
        "base_model_file_path": str(base_model_file_path),
        "delivery_dates": delivery_dates,
    }

    optimizer = ResourceAvailabilityGeneticAlgorithmOptimizer(
        state_model=state_model,
        agents_model_file=agents_file_name,
        agents_model_file_path=agents_file_path,
        simulation_starter=simulation_starter,
        simulation_start_time=simulation_start_time,
        scenario_settings=scenario_settings,
        project_path=PROJECT_PATH,
        result_path=result_path,
        initial_schedule_file_path=initial_schedule_path,
        sim_config=sim_config,
        num_generations=10,
        population_size=4,
        mutation_rate=0.5,
    )

    best_schedule = optimizer.optimize()

    import pandas as pd

    if best_schedule is not None:
        best_df = pd.DataFrame.from_dict(best_schedule["availability"], orient="index")
        best_df.to_excel(
            "C:/Users/kalathiya/Desktop/best_schedule_dynamic.xlsx",
            index_label="Resource",
        )
        print("Best schedule saved as best_schedule_dynamic.xlsx")

        # Final KPI of the best schedule (sequential eval for reporting)
        _, final_score = optimizer._get_trial_evaluation(best_schedule)
        print(f"Final KPI score of best schedule: {final_score:.4f}")

        with open("C:/Users/kalathiya/Desktop/kpi_score.txt", "w") as f:
            f.write(f"Final KPI Score: {final_score:.4f}\n")

    if best_schedule is not None:
        print("\nBest Schedule Found:")
        for resource, availability in best_schedule["availability"].items():
            print(f"{resource}: {availability}")
    else:
        print("\nNo valid schedule found during optimization.")

    generations = list(range(1, len(optimizer.best_scores) + 1))

    # ---- Plot GA convergence ----
    from pathlib import Path
    import matplotlib.pyplot as plt

    # if you already have something like: result_path = ".../results/six_orders_genetic.pkl"
    out_pkl = Path(result_path)

    # Decide where to save the PNG
    if out_pkl.suffix:  # result_path points to a file (.pkl)
        out_dir = out_pkl.parent  # save alongside the pkl
        prefix = out_pkl.stem
    else:  # result_path is a directory
        out_dir = out_pkl
        prefix = "ga_results"

    out_dir.mkdir(parents=True, exist_ok=True)

    out_png = out_dir / f"{prefix}_ga_convergence.png"

    # --- your plotting code above this ---
    plt.figure(figsize=(10, 6))
    plt.plot(generations, optimizer.best_scores, label="Best Score", marker="o")

    mean_scores = getattr(
        optimizer, "mean_scores", getattr(optimizer, "avg_scores", [])
    )
    worst_scores = getattr(optimizer, "worst_scores", [])

    if mean_scores:
        plt.plot(generations, mean_scores, label="Mean Score", marker="x")
    if worst_scores:
        plt.plot(generations, worst_scores, label="Worst Score", marker="s")

    plt.title("GA Convergence Over Generations")
    plt.xlabel("Generation")
    plt.ylabel("KPI Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(out_png, dpi=150)
    plt.close()

    print(f"Saved plot to: {out_png}")
