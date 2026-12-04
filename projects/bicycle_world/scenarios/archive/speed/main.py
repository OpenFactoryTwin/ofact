from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from projects.bicycle_world.scenarios.speed.Train_Settings import (
    get_train,
    set_train,
    get_weights,
    set_weights,
    get_validation,
    get_optimiser,
    set_optimiser,
    get_n_sa_list,
    set_n_sa_list,
    get_failed_list,
    set_failed_list,
    get_negotiation_list,
    set_negotiation_list,
    get_loss_list,
    set_loss_list,
    get_answer,
    set_answer,
)
from ofact.planning_services.model_generation.persistence import (
    get_state_model_file_path,
    deserialize_state_model,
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
from collections import OrderedDict, defaultdict
import copy
import torch
import psutil
import gc
import os
from ofact.twin.utils import setup_dual_logger


def avarage_optimizer(optimizers):
    state_dicts = optimizers
    avg_state_dict = state_dicts[0]  # Initialisiere mit dem ersten Optimizer
    """
    # Mitteln der `state`-Daten (Gradienten-Momente etc.)
    for param_id, param_state in avg_state_dict['state'].items():
        for key in param_state:  # Beispiel: exp_avg, exp_avg_sq
            if isinstance(param_state[key], torch.Tensor):
                # Mittelwert über alle Optimizer für diesen Key
                param_state[key] = torch.mean(
                    torch.stack([sd['state'][param_id][key] for sd in state_dicts]), dim=0)
    """
    optimizers[0] = avg_state_dict
    set_optimiser([optimizers[0]])
    torch.save(optimizers[0], "optimizer.pth")


def create_dt(order_amount, ending="pkl"):
    if ending == "pkl":
        deserialize_required = False
    else:
        deserialize_required = True
    digital_twin_file_name = f"base.{ending}"  # base.xlsx  ._wo_material_supply
    state_model_file_path = get_state_model_file_path(
        project_path=PROJECT_PATH,
        state_model_file_name=digital_twin_file_name,
        path_to_model="scenarios/current/models/state/",
    )
    state_model_generation_settings = {
        "order_generation_from_excel": False,
        "customer_generation_from_excel": False,
        "customer_amount": 5,
        "order_amount": order_amount,
        "order_type": OrderType.PRODUCT_CONFIGURATOR,
    }
    state_model = deserialize_state_model(
        state_model_file_path,
        persistence_format=ending,
        state_model_generation_settings=state_model_generation_settings,
        deserialization_required=deserialize_required,
    )
    return state_model


def combine_agent_dicts(agent_dicts):
    combined = defaultdict(lambda: {"True": 0, "False": 0})
    for agent in agent_dicts:
        for output, counts in agent.items():
            combined[output]["True"] += counts.get("True", 0)
            combined[output]["False"] += counts.get("False", 0)
    return dict(combined)


def save_dict_to_excel(combined_dict, filename="agent_results.xlsx", run_index=0):
    df = pd.DataFrame.from_dict(combined_dict, orient="index")
    df.index.name = "Output Neuron"

    # Sheet name like "Run_1", "Run_2", ...
    sheet_name = f"Run_{run_index + 1}"

    if not os.path.exists(filename):
        # Create new Excel file
        with pd.ExcelWriter(filename, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name)
    else:
        # Append new sheet to existing file
        with pd.ExcelWriter(
            filename, engine="openpyxl", mode="a", if_sheet_exists="replace"
        ) as writer:
            df.to_excel(writer, sheet_name=sheet_name)


def main():
    logging = setup_dual_logger()
    logging.warning("NEW ROUND", extra={"obj_id": "MAIN"})
    print("STATUS: Starting Execution")
    # logging.debug('This will get logged')
    store_digital_twin_ = True
    simulate_ = True
    train = False
    order_amount = 30
    if train:
        set_train(train)
        epoche = 10
        convergenz_vektor = []
        vali = True
        run = True
        negotiation_list = []
        simulation_time_list = []
        order_list = []
        loss_list = []

        if True:
            set_weights([1])  # nimmt vorhandene weights zum trainieren
    else:
        run = True
        set_weights([1])
        epoche = 0
        vali = False

    state_model = create_dt(order_amount, "pkl")  # ending='pkl' or 'xlsx'

    #   deserialisation_required True for xlsx and False for pkl
    if simulate_:
        agents_file_name = (
            "base_19_6.xlsx"  # "base_19_6.xlsx"base_wo_material_supply_19.xlsx
        )

        simulation_starter = SimulationStarterBicycleWorld(
            project_path=PROJECT_PATH,
            path_to_models="/scenarios/current",
            xmpp_server_ip_address=XMPP_SERVER_IP_ADDRESS,
            xmpp_server_rest_api_port=XMPP_SERVER_REST_API_PORT,
            xmpp_server_shared_secret=XMPP_SERVER_SHARED_SECRET,
            xmpp_server_rest_api_users_endpoint=XMPP_SERVER_REST_API_USERS_ENDPOINT,
        )

        digital_twin_update_paths = {}  # "resource_schedule": "settings.xlsx"}

        digital_twin_result_path = Path(
            str(PROJECT_PATH), "scenarios/current/results/six_orders.pkl"
        )

        statemodel_dict = {}
        i = 0
        start_time_simulation = max(
            [order.order_date for order in state_model.get_orders()]
        )
        while run:
            logging.warning("New Iteration", extra={"obj_id": "MAIN"})
            statemodel_dict = copy.deepcopy(state_model)
            run_time = simulation_starter.simulate(
                digital_twin=statemodel_dict,
                start_time_simulation=start_time_simulation,
                digital_twin_update_paths=digital_twin_update_paths,
                agents_file_name=agents_file_name,
                order_agent_amount=20,
                digital_twin_result_path=digital_twin_result_path,
            )

            not_finished_order = statemodel_dict.get_number_of_orders_not_finished()
            if not_finished_order == 30:
                print("Schlecht")
            print(f"Unter Validation Zeit: {get_validation()}")
            print(f"Nicht beendete Orders: {not_finished_order}")
            delivery_list = []
            release_list = []
            for order in statemodel_dict.get_orders():
                if order.delivery_date_actual is not None:
                    delivery_list.append(order.delivery_date_actual)
                if order.release_date_actual is not None:
                    release_list.append(order.release_date_actual)
            try:
                simulation_time = max(delivery_list) - min(release_list)
                print(f"Simulationszeit: {simulation_time}")
            except:
                print("kein delivery date")
                simulation_time = pd.Timedelta(days=4)
            # get_order_delivery_date_actual
            print(f"Durchlauf: {i}")
            print(f"Trainingsstatus: {get_train()}")

            failed_negotiation = get_failed_list()
            failed_negotiation = np.sum(failed_negotiation)
            set_failed_list([])
            print(
                f"Fehlgeschlagene Verhandlungen {failed_negotiation}"
            )  # | {np.sum(get_negotiation_list())}')
            print(
                f"Memory {torch.cuda.memory_allocated()} und {torch.cuda.memory_reserved()}"
            )
            print(f"Ram: {psutil.Process().memory_info().rss / 1024**2:.2f} MB")

            if train:
                weight = get_weights()
                old_avarage_weight = weight.pop(0)
                averaged_weights = OrderedDict()

                # Iteriere über die Schlüssel der ersten OrderedDict (alle sollten gleiche Schlüssel haben)

                for key in weight[0].keys():
                    # Staple alle Werte für den aktuellen Schlüssel und berechne den Mittelwert
                    stacked_values = torch.stack(
                        [w[key].float() for w in weight]
                    )  # Stapelt entlang der ersten Dimension
                    averaged_weights[key] = stacked_values.mean(
                        dim=0
                    )  # Mittelwert entlang der Stapeldimension

                set_weights([averaged_weights])
                torch.save(averaged_weights, "model_weights.pth")

                optimiser = get_optimiser()
                optimiser = avarage_optimizer(optimiser)
                N_sa_list = get_n_sa_list()
                N_sa_list.pop(0)
                na_dict = N_sa_list[0]
                """
                for sa in N_sa_list:
                    for key in sa.keys():
                        for action in range(sa[key].shape[0]):
                            if key in na_dict:
                                if action in na_dict[key]:
                                    if sa[key][action] > na_dict[key][action]:
                                        na_dict[key][action] = sa[key][action]
                                else:
                                    na_dict[key][action] = sa[key][action]
                            else:
                                na_dict[key]=np.array(np.zeros(9))
                                na_dict[key][action] = sa[key][action]
                """
                for sa in N_sa_list:
                    for key, values in sa.items():
                        if key not in na_dict:
                            na_dict[key] = np.zeros_like(values)
                        na_dict[key] = np.maximum(na_dict[key], values)

                set_n_sa_list([na_dict])
                torch.save(na_dict, "na_dict.pt")
                #                save_dict_to_excel(na_dict, filename='na_result.xlsx', run_index=i)
                # except:
                # print('kein on end')

                answer = get_answer()
                exel_tabel = combine_agent_dicts(answer)
                save_dict_to_excel(exel_tabel, run_index=i)
                set_answer([])

                # convergenz_vektor.append((failed_negotiation+1)*(simulation_time.total_seconds()/((order_amount+1))))
                loss_list.append(sum(get_loss_list()))
                set_loss_list([])
                amount_negotiated = np.sum(get_negotiation_list())
                set_negotiation_list([])
                negotiation_list.append(failed_negotiation / amount_negotiated)
                simulation_time_list.append(simulation_time.total_seconds() / 60)
                order_list.append(not_finished_order)
                plt.plot(range(len(negotiation_list)), negotiation_list)
                plt.title(
                    "Verhältnis nicht erfolgreiche Verhandlungen / alle Verhandlungen (klein=gut)"
                )
                plt.show()
                plt.plot(range(len(order_list)), order_list)
                plt.title("Nicht abgeschlossene Orders (klein=gut)")
                plt.show()
                plt.plot(range(len(loss_list)), loss_list)
                plt.title("Loss")
                plt.show()
                plt.plot(range(len(simulation_time_list)), simulation_time_list)
                plt.title("Simulation Time (min)")
                plt.show()

                if i % epoche == epoche - 1:
                    set_train(False)

            if vali:
                if i % epoche == 0:
                    vali_dict = {}
                    vali_dict["order not finished"] = (
                        statemodel_dict.get_number_of_orders_not_finished()
                    )
                    vali_dict["sim time"] = simulation_time
                    vali_dict["run time"] = run_time
                    save_dict_to_excel(
                        vali_dict, filename="validierung.xlsx", run_index=i
                    )
                    validation = get_validation()
                    if statemodel_dict.get_number_of_orders_not_finished() == 0:
                        if validation:
                            if simulation_time < pd.Timedelta(hours=8, minutes=30):
                                print("Glückwunsch")
                                run = False
                            else:
                                set_train(True)
                        else:
                            set_train(True)
                    else:
                        set_train(True)
            else:
                run = False
            train = get_train()
            i += 1
            if i == epoche + 1:
                run = False
            gc.collect()  # Python-Garbage-Collector manuell triggern
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
