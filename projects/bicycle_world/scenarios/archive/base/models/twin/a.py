import os
import statistics
from statistics import mean

from ofact.planning_services.model_generation.static_state_model_generator import (
    StaticStateModelGenerator,
)
from ofact.twin.state_model.processes import ValueAddedProcess
from ofact.settings import ROOT_PATH

durations = [
    50,
    402,
    62,
    63,
    98,
    106,
    127,
    82,
    97,
    57,
    401,
    20,
    56,
    61,
    91,
    21,
    112,
    55,
    33,
    48,
    74,
    54,
    68,
    64,
    109,
    75,
    78,
    61,
    191,
    58,
    84,
    94,
    38,
    39,
    31,
    89,
    115,
    154,
    122,
    108,
    25,
    64,
    91,
    64,
    97,
    52,
    25,
    93,
    57,
    110,
    77,
    21,
    59,
    180,
    62,
    93,
    92,
    423,
    121,
    45,
    125,
    45,
    426,
    132,
    30,
    135,
    409,
    88,
    143,
    82,
    70,
    66,
    124,
    74,
    72,
    32,
    79,
    62,
    52,
    110,
    111,
    122,
    77,
    90,
    57,
    73,
    421,
    160,
    401,
    108,
    53,
    65,
    87,
    1,
    91,
    129,
    111,
    94,
    84,
    129,
    49,
    30,
    94,
    57,
    94,
    73,
    175,
    126,
    73,
    26,
    101,
    169,
    148,
    43,
    45,
    118,
    123,
    80,
    54,
    73,
    65,
    50,
    122,
    61,
    46,
    36,
    144,
    27,
    124,
    116,
    53,
    59,
    93,
    76,
    33,
    92,
    80,
    88,
    191,
    90,
    119,
    50,
    70,
    90,
    62,
    76,
    133,
    39,
    106,
    112,
    37,
]
# normal_distributions = ["NormalDistribution(" + str(duration) + ", " + str(duration / 20) + ")"
#                         for duration in durations]
# for normal_distribution in normal_distributions:
#     print(normal_distribution)

print("Durations: ", mean(durations))

# #### settings ####################################################################################################
mode = "SIMULATION"
# mode = "REAL_WORLD"
pickle_ = True

digital_twin_file_name = "base_general_wo_material_supply"
digital_twin_xlsx_path = os.path.join(ROOT_PATH, rf"{digital_twin_file_name}.xlsx")

digital_twin_pickle_path = os.path.join(ROOT_PATH, rf"{digital_twin_file_name}.pkl")
digital_twin_objects = StaticStateModelGenerator.from_pickle(
    digital_twin_pickle_path=digital_twin_pickle_path
)

digital_twin = digital_twin_objects.get_state_model()

feature_process_mapping = {}
for process in digital_twin.processes[ValueAddedProcess]:
    if process.feature in feature_process_mapping:
        feature_process_mapping[process.feature].append(process)
    else:
        feature_process_mapping[process.feature] = [process]

order_process_times = []
order_process_times_mean = []
main_resource_process_times = {}
order_order_processes = []
process_materials_needed = []
for order in digital_twin.order_pool:
    #    for feature_process_mapping
    order_processes = []
    for feature in order.features_requested:
        if feature.name == "customer delivery":
            continue
        order_processes.extend(feature_process_mapping[feature])
    order_order_processes.append(order_processes)
    process_times = []
    for process in order_processes:
        if (
            process.name != "main part unloading"
            and process.name != "customer delivery"
        ):
            output_entity_types = [
                entity_Type
                for entity_Type, amount in process.get_possible_output_entity_types()
            ]
            materials_needed = sum(
                [
                    amount
                    for entity_type, amount in process.get_necessary_input_entity_types()
                    if "Main Part AGV" not in entity_type.name
                    and entity_type not in output_entity_types
                ]
            )
            process_materials_needed.append(materials_needed)
        process_time = process.get_expected_process_lead_time(distance=0)
        main_resource = process.get_resource_groups()[0].main_resources[0]
        main_resource_process_times.setdefault(main_resource, []).append(process_time)
        process_times.append(process_time)

    print(statistics.mean(process_times))
    order_process_times.extend(process_times)
    order_process_times_mean.append(statistics.mean(process_times))
print("--------------------------------------------")
print(f"{str('Mean process times'):35} {int(statistics.mean(order_process_times)):5} s")
print("--------------------------------------------")
for resource, process_times in main_resource_process_times.items():
    print(f"{resource.name:35} {int(statistics.mean(process_times)):5} s")

order_processes_lengths = []
for processes in order_order_processes:
    order_processes_lengths.append(len(processes))
print(
    f"{str('Mean processes per order'):35} {statistics.mean(order_processes_lengths)}"
)
print(f"{str('Min processes per order'):35} {min(order_processes_lengths)}")
print(f"{str('Max process per order'):35} {max(order_processes_lengths)}")

print(statistics.mean(process_materials_needed))
