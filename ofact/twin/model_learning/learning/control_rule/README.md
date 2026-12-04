# Decision Learning for Digital Twin

This project learns control decisions from discrete material-flow data
and turns them into reusable control models for a digital twin.
In the current implementation v1.. the `main.py` is the main
orchestrator, and the control model is built around the `ControlModel`
base class. The learning chain is:

``` text
Raw execution + order data [known as executions.xlsx and orders.xlsx]
        ↓
Data validation
        ↓
Event replay
        ↓
Switch learning
        ↓
Routing learning
        ↓
Dispatch learning
        ↓
Model bundles
        ↓
Inference
        ↓
Control decision
```

The worker-specific control chain is:

``` text
Switch → Routing → Station Dispatch
```

There is also a separate centralized path:

``` text
Global Dispatch
```

The worker-specific path learns whether a worker stays or moves, where
the worker should move, and which order should be processed at the
selected station. Global dispatch instead ranks the active orders at
shop-floor level.

------------------------------------------------------------------------

# 1. Project structure

The control-rule implementation sits under the OFact learning package.

A project is created under:

``` text
projects/
└── <project_name>/
    ├── twin/
    ├── scenarios/
    │   └── current/
    │       └── data/
    │           ├── executions.xlsx
    │           └── orders.xlsx
    └── models/
        └── twin/
            ├── switch/
            │   └── switch_model_bundle.pkl
            ├── routing/
            │   └── routing_model_bundle.pt
            └── dispatch/
                ├── station_dispatch_bundle.pt
                └── global_dispatch_bundle.pt
            |__ inference.json
```

The important point is that the project name is used to build the
project location. The base class creates the paths instead of each
learning stage defining its own project paths.

------------------------------------------------------------------------

# 2. The `ControlModel` base class

`control_model.py` defines the contract that a control model must
follow.

`ControlModel` is an abstract base class. It holds the common state and
provides the helpers that the control model uses for training
and inference.

The current implementation provides:

-   project path resolution
-   loaded/trained model state
-   switch, routing, station and global bundles
-   worker discovery
-   station discovery
-   trained feature discovery
-   inference schema validation
-   the required training/loading/saving/decision interface

The implementation in `main.py` is:

``` python
class LearnedControlModel(ControlModel): ...
```

The base class is therefore the interface. `LearnedControlModel`
supplies the actual implementation.

## 2.1 The contract

A control model is expected to implement:

``` python
prepare_training_data(...)
train(...)
save(...)
load(...)
decide(...)
```

### `prepare_training_data()`

This prepares the data required by the learning stages.

For the current model it:

1.  loads the execution and order files
2.  validates and normalizes them
3.  runs event replay
4.  reconstructs the decision dataframes used by the learning stages

In short, this stage prepares the training examples.

### `train(...)`

This runs the learning chain:

``` text
Switch
   ↓
Routing
   ↓
Station Dispatch + Global Dispatch
```

Switch and routing are treated as add-on stages. If the shop floor does
not have meaningful mobile-worker switching, those stages are skipped
while dispatch learning still continues.

### `save(...)`

This saves the trained output/reporting result to the requested output
directory. The actual model bundles are written by their respective
learning pipelines.

### `load(...)`

This loads the trained bundles and reconstructs the runtime models.

Station and global dispatch bundles are required for dispatch inference.
Switch and routing bundles are optional because those stages may
legitimately have no trained model.

### `decide(...)`

This is the runtime control interface.

``` python
model.decide(state, stage="switch")
model.decide(state, stage="routing")
model.decide(state, stage="dispatch")
```

It is responsible for taking the incoming state, validating it,
selecting the correct scope/model, scoring the candidates and returning
the selected decision.

------------------------------------------------------------------------

# 3. Base-class helpers you should use

Do not hard-code model feature lists, worker names or station names in
inference code.

The base class already provides the helpers for this.

## `get_project_config()`

This creates the project-specific paths:

``` python
config = model.get_project_config(project_name="my_project")
```

The important paths are:

``` text
project_dir
data_dir
process_execution_log
planned_order_log
output_model_path
switch_model_path
routing_model_path
station_dispatch_model_path
global_dispatch_model_path
```

The paths are generated from:

``` text
projects/<project_name>/
```

## `get_trained_features()`

After loading the bundles:

``` python
model.load()

switch_features = model.get_trained_features(stage="switch")
routing_features = model.get_trained_features(stage="routing")
dispatch_features = model.get_trained_features(stage="dispatch", scope_key="worker_1")
```

This returns the exact ordered feature list stored with the trained
bundle.

That is important because inference must use the same feature schema and
ordering that was used during training.

## `get_modeled_workers()`

``` python
workers = model.get_modeled_workers()
```

This returns the workers for which models were actually trained.

Do not assume every worker in the raw data has a trained model.

## `get_modeled_stations()`

``` python
stations = model.get_modeled_stations()
```

This returns the stations represented in the station/global model
bundles.

## `validate_inference_schema()`

Before inference, the candidate dataframe can be checked against the
trained feature contract:

``` python
features = model.get_trained_features(stage="dispatch")
model.validate_inference_schema(candidates_df, features)
```

The validation catches missing base features and type drift before the
model is called.

The base class intentionally separates the raw/base features from
derived ranking features. The derived features are expected to be
created by the same enrichment logic used by the pipeline.

------------------------------------------------------------------------

# 4. `config.py` is the learning control panel

`config.py` contains the single `Settings` object used across the
learning code.

The purpose is to keep the important learning parameters in one place.

Examples include:

``` python
seed = 42
epochs = 100
global_epochs = 20
learning_rate = 0.005
early_stopping_patience = 5
train_test_split_ratio = 0.80
min_switch_decisions = 20
min_routing_rankable_decisions = 10
min_dispatch_decisions = 10
embedding_dim = 32
attention_heads = 1
physics_loss_weight = 0.025
```

It also contains the model and run roots and the feature definitions.

The main feature groups are:

``` text
base_features
switch_features
routing_features
global_dispatch_features
additional_enrichment_features
```

The current base features, limited to in scope are:

``` text
waiting_time == to learn [LIFO, FIFO]
time_due == to learn [EDD]
estimated_processing_time_s == to learn [SPD ]
urgency_flag == to learn [Urgency rules]
priority == to learn [priority rules]
past_due == computed from time_due
```


Switch features include worker/station queue behaviour such as:

``` text
dwell_time_sec
consecutive_picks_here
hour_of_day
queue_depth
queue_max_wait
queue_mean_wait
best_other_queue_depth
best_other_queue_max_wait
best_other_queue_mean_wait
queue_depth_advantage
queue_max_wait_advantage
queue_mean_wait_advantage
```

Routing features include queue comparisons and travel information such
as:

``` text
queue_depth
queue_mean_wait
queue_max_wait
queue_depth_vs_max
queue_depth_vs_mean
queue_wait_vs_max
queue_wait_vs_mean
candidate_vs_current_depth
candidate_vs_current_wait
candidate_vs_current_mean_wait
queue_depth_rank
queue_wait_rank
travel_time_sec
travel_rank
travel_vs_best
dwell_time_sec
is_current_station
```

Global dispatch has its own feature representation because the candidate
pool is the complete shop-floor queue.

The feature definitions in `config.py` are the starting point. The final
inference contract should always be taken from the saved bundle using
`get_trained_features()`.

------------------------------------------------------------------------

# 5. Starting a new control-model project

## Step 1 --- Set the project name

Create the model using the project name, note, the project name must exist as a directory in the 
projects folder of ofact.:

``` python
model = LearnedControlModel(
    project_name="my_project",
    run_id="run_001",
    simulation_id="my_simulation",
    mode=SETTINGS.mode,
    teacher_forcing=SETTINGS.teacher_forcing,
    include_challengers=True,
)
```

This resolves the project to:

``` text
projects/my_project/
```

The base class then builds the required input and model paths.

------------------------------------------------------------------------

# 6. Put the scenario data in the expected location

For the current implementation, the main input files are:

``` text
projects/my_project/scenarios/current/data/executions.xlsx
projects/my_project/scenarios/current/data/orders.xlsx
```

`executions.xlsx` is mandatory.

`orders.xlsx` supplies order information that may not exist in the
execution log, such as:

``` text
order_id
product_class
release_date
due_date
```

The input loader normalizes column names, applies known aliases, checks
required columns and converts date/time fields.

The execution input currently requires:

``` text
start_time
end_time
order_id
main_resource
origin_resource
destination_resource
```

The order input requires:

``` text
order_id
product_class
release_date
due_date
```

The exact accepted aliases are handled by `data_validation.py`, so
upstream files do not have to use the exact spelling of every internal
column.

------------------------------------------------------------------------

# 7. Raw data loading and preparation

The first call is:

``` python
inputs, replay = model.prepare_training_data()
```

The loading stage calls:

``` python
load_and_validate_pipeline_inputs(...)
```

The validation process:

1.  reads the Excel files
2.  normalizes column names
3.  maps known aliases
4.  checks required columns
5.  converts date/time fields
6.  returns the clean execution and order tables

The result contains:

``` python
inputs["execution_df"]
inputs["order_df"]
```

The current `main.py` passes an empty manual transport dataframe into
replay. When movement events exist in the execution log, travel time can
be derived from those events.

------------------------------------------------------------------------

# 8. Event replay

After validation, `main.py` runs:

``` python
replay = run_event_replay(
    execution_df=inputs["execution_df"],
    order_df=inputs["order_df"],
    transport_df=manual_transport,
    teacher_forcing=model.manifest["teacher_forcing"],
)
```

Replay is important because the raw execution log is not yet a
machine-learning training table.

Replay reconstructs the historical production flow and creates the
decision context.

The important outputs are:

``` text
order_flow
decision_events
switch_df
routing_df
station_queue_df
global_queue_df
```

The replay reconstructs things such as:

-   when an order became available
-   when it entered a queue
-   how long it waited
-   which worker made the decision
-   which station was involved
-   which order was actually picked
-   whether a worker switched station
-   which station was actually reached

This reconstructed decision context becomes the labelled data for
supervised learning.

For order arrival, the current logic uses the order's release date for
its first operation and the end of the previous operation for later
operations. This avoids deriving queue arrival from an execution row
that does not exist yet for a candidate that has not been picked.

------------------------------------------------------------------------

# 9. The learning stages

After replay, `main.py` runs the learning stages in order.

``` text
replay
  ↓
switch
  ↓
routing
  ↓
dispatch
```

The call is:

``` python
model.train()
```

Internally:

``` python
self.switch = run_switch_pipeline(...)
self.routing = run_routing_pipeline(...)
self.dispatch = run_full_dispatch_pipeline(...)
```

------------------------------------------------------------------------

# 10. Stage 1 --- Switch learning

Switch learning answers:

> Should this worker stay at the current station or move to another
> station?

The label is:

``` text
0 = stay
1 = switch
```

The switch model is worker-specific.

A typical decision contains information such as:

``` text
worker
decision_id
current station
dwell time
queue depth
queue waiting information
other-station queue information
will_switch
```

The pipeline uses chronological validation and searches tree/threshold
combinations rather than simply fixing one threshold.

The selected threshold is stored in the worker's model bundle and is
used again during inference.

Workers without enough valid switch decisions can be skipped.

This is not automatically a failure. A fixed-station shop floor may
simply have no meaningful switch decision to learn.

------------------------------------------------------------------------

# 11. Stage 2 --- Routing learning

Routing only matters when the worker should move.

It answers:

> If the worker moves, which station should be the destination?

The routing pipeline receives the replay routing candidates together
with switch results.

It produces information such as:

``` text
routing_pred_score
routing_pred_station
routing_trigger
routing_executed
routing_station_used
```

The routing model is worker-specific.

The routing stage can use both:

``` text
MLP list ranker
LightGBM LambdaRank
```

The selected model is stored in the worker bundle.

The selection is based on the chronological holdout metrics, using Top-1
first, followed by MRR and NDCG.

Travel time is part of the routing feature set, together with queue
conditions and relative candidate-vs-current-station information.

------------------------------------------------------------------------

# 12. Stage 3 --- Dispatch learning

Dispatch answers:

> Given the available queue, which order should be processed next?

There are two dispatch scopes.

## Station dispatch

Station dispatch is worker-specific:

``` text
Worker
  ↓
Station
  ↓
Waiting orders
```

It asks:

> Given that this worker is at this station, which waiting order should
> be selected?

## Global dispatch

Global dispatch is centralized:

``` text
GLOBAL
  ↓
All active order candidates
```

It asks:

> If the whole shop floor could choose directly, which active order
> should be selected?

These are different decision problems, so both models are kept
separately.

------------------------------------------------------------------------

# 13. Preparing dispatch data

The dispatch pipeline combines:

``` python
station_queue_df
global_queue_df
switch_df
routing_df
```

The station data is enriched with the upstream switch and routing
context.

An important detail is that the routing result from Decision N describes
where the worker goes for Decision N+1.

Therefore the routing result is shifted before it is compared with the
current dispatch station.

Conceptually:

``` text
Decision 10
    routing → Station B
          ↓
Decision 11
    dispatch at Station B
```

This is necessary for correct end-to-end propagation evaluation.

------------------------------------------------------------------------

# 14. Candidate formatting and features

Dispatch candidates are grouped by decision.

For station dispatch the decision scope is effectively:

``` text
worker + station + decision_id
```

For global dispatch:

``` text
GLOBAL + decision_id
```

Each candidate is represented by its operational features.

Typical dispatch inputs include:

``` text
waiting_time
time_due
estimated_processing_time_s
urgency_flag
priority
past_due
```

The pipeline then creates relative, within-decision features such as:

``` text
arrival_rank
time_due_rank
priority_rank
waiting_time_rank
```

Global dispatch also uses features describing the candidate's station
queue, for example:

``` text
candidate_station_queue_depth
candidate_station_mean_wait
candidate_station_max_wait
candidate_station_depth_rank
candidate_station_wait_rank
```

Ranking features are created within the decision candidate set. This is
important because the model is learning which candidate is preferred
relative to the other candidates in the same decision.

Do not manually reproduce this enrichment for inference if the existing
pipeline helper can do it. Use the same enrichment/scoring path used by
`score_scope()`.

------------------------------------------------------------------------

# 15. Candidate reduction

The dispatch pipeline also contains candidate-reduction logic.

The reduction must not remove the historical picked candidate.

`candidate_reduction.py` contains validation for this. For Pareto
pruning, the key requirement is that a ground-truth picked candidate is
never removed from its decision candidate set.

This should be validated on a new dataset before relying on the
reduction.

The principle is simple:

``` text
reduce the search space
        ↓
keep all decision-relevant candidates
        ↓
never remove the historical winner
```

------------------------------------------------------------------------

# 16. Training and the champion/challenger setup

The dispatch stage uses a champion/challenger structure.

For every learnable station scope, the pipeline first builds the
predictive champion.

The champion is selected from the predictive models.

The current candidates are:

``` text
MLP list ranker
Transformer ranker
```

The Transformer is subject to the configured minimum training and
validation decision requirements.

The champion is selected using the validation/selection logic
implemented in the dispatch pipeline. The selected architecture and its
validation metrics are stored in the bundle.

The champion is the model used as the main predictive model.

------------------------------------------------------------------------

# 17. PINN challenger

When:

``` python
include_challengers = True
```

the pipeline also trains a PINN challenger.

The PINN uses the same candidate-ranking model family as the MLP, but
adds physics-informed loss terms during later training stages.

The process is:

``` text
Stage 1
normal predictive ranking
full learning rate
no physics penalty

        ↓

Stage 2
physics-informed fine tuning
0.2 × configured learning rate

        ↓

Stage 3
physics-informed fine tuning
0.05 × configured learning rate
```

The model keeps the best weights across these stages.

The physics information is derived from operational variables such as:

``` text
waiting_time
estimated_processing_time_s
time_due
priority
urgency_flag
```

The physics penalty uses the discovered physical tendency as a soft
target distribution and applies KL divergence.

The challenger is evaluated separately. It does not silently replace the
champion.

------------------------------------------------------------------------

# 18. Champion/challenger at each learning stage

The roles are different depending on the stage.

## Switch

The switch stage uses the selected worker-specific decision-tree model
and threshold.

The important comparison is against the configured benchmarks and
chronological validation results.

The stored switch bundle contains the selected tree parameters,
threshold, metrics and worker models.

## Routing

Routing has a selected worker model:

``` text
MLP list ranker
       vs
LightGBM LambdaRank
```

The better model on the chronological holdout becomes the selected model
for that worker.

The bundle keeps the model information and holdout metrics.

## Dispatch

Dispatch has the explicit champion/challenger structure:

``` text
Champion
    MLP or Transformer

Challenger
    PINN
```

The champion is the primary model.

The PINN is trained and scored separately when challengers are enabled.

Both receive scores during evaluation, so their behaviour can be
compared without changing the main production decision model.

------------------------------------------------------------------------

# 19. What is saved

The trained bundles are saved under the project model directory.

For a project called `flowshop_sim`:

``` text
projects/flowshop_sim/models/twin/
├── switch/
│   └── switch_model_bundle.pkl
├── routing/
│   └── routing_model_bundle.pt
└── dispatch/
    ├── station_dispatch_bundle.pt
    └── global_dispatch_bundle.pt
```

## Switch bundle

The switch bundle contains information including:

``` text
worker models
worker hyperparameters
decision thresholds
features
training/evaluation information
bundle version
```

## Routing bundle

The routing bundle contains:

``` text
features
worker models
worker scalers
selected model
holdout metrics
test decision IDs
feature importance
training configuration
bundle version
```

## Station dispatch bundle

The station bundle is structured approximately as:

``` text
worker_scopes
    ↓
worker
    ↓
station
    ↓
champion
challenger
scaler
training metadata
physics information
```

It also records skipped workers and compatibility information.

## Global dispatch bundle

The global bundle contains one global scope:

``` text
global_scope
    ↓
champion
challenger
features
physics
selection/evaluation information
```

------------------------------------------------------------------------

# 20. Loading the trained control model

For inference:

``` python
model = LearnedControlModel(
    project_name="flowshop_sim",
    run_id="inference_001",
    simulation_id="test",
    mode="eval",
    teacher_forcing=True,
    include_challengers=True,
)

model.load()
```

After loading, inspect the actual trained contract:

``` python
print(model.get_modeled_workers())
print(model.get_modeled_stations())

print(model.get_trained_features(stage="switch"))
print(model.get_trained_features(stage="routing"))
print(model.get_trained_features(stage="dispatch", scope_key="worker_1"))
```

This is the safest way to know what the loaded model expects.

Do not assume that the configured feature list is identical to every
saved bundle. The bundle is the final inference contract.

------------------------------------------------------------------------

# 21. The inference file

The current `main.py` test flow reads:

``` text
projects/<project_name>/models/twin/inference.json
```

So after training/loading the model, place the inference payload here:

``` text
projects/
└── flowshop_sim/
    └── models/
        └── twin/
            └── inference.json
```

The payload has three sections:

``` json
{
    "switch": [...],
    "routing": [...],
    "dispatch": [...]
}
```

These represent the three decision stages.

The actual feature columns must match the trained model contract.

Use:

``` python
model.get_trained_features(...)
```

to inspect the expected features and:

``` python
model.validate_inference_schema(...)
```

to catch schema/type problems.

------------------------------------------------------------------------

# 22. Inference decision flow

## Switch

Create the switch dataframe:

``` python
switch_state = pd.DataFrame(payload["switch"])

decision = model.decide(switch_state, stage="switch")
```

The result contains the worker and the switch decision, including the
probability and threshold used.

The decision is:

``` text
will_switch = 0
```

or:

``` text
will_switch = 1
```

## Routing

If routing is required:

``` python
routing_candidates = pd.DataFrame(payload["routing"])

decision = model.decide(routing_candidates, stage="routing")
```

The routing model scores the candidate stations and selects the
highest-ranked station.

If no routing model is available for that worker, the current runtime
has a nearest-travel-time fallback.

## Dispatch

At the selected/current station:

``` python
dispatch_candidates = pd.DataFrame(payload["dispatch"])

decision = model.decide(dispatch_candidates, stage="dispatch")
```

The dispatch path:

1.  identifies the worker scope if one exists
2.  selects the correct worker/station scope
3.  enriches the candidates
4.  validates the expected feature schema
5.  scales using the saved scaler where required
6.  rebuilds/runs the saved model
7.  assigns `champion_score`
8.  selects the highest-scoring candidate

------------------------------------------------------------------------

# 23. The important inference rule

Inference should not retrain.

The runtime flow is:

``` text
load bundles
    ↓
identify worker/station scope
    ↓
get trained feature contract
    ↓
validate incoming data
    ↓
enrich candidates
    ↓
apply saved scaler
    ↓
run saved model
    ↓
score candidates
    ↓
select highest score
```

Training and inference therefore use the same learned schema but have
different responsibilities.

------------------------------------------------------------------------

# 24. A complete sample flow

A normal training run can be kept simple:

``` python
from ofact.twin.model_learning.learning.control_rule.config import SETTINGS
from ofact.twin.model_learning.learning.control_rule.main import LearnedControlModel

model = LearnedControlModel(
    project_name="flowshop_sim",
    run_id="sim_01",
    simulation_id="test_simulation",
    mode="train",
    teacher_forcing=True,
    include_challengers=True,
)

# 1. Load raw data and construct decision examples
inputs, replay = model.prepare_training_data()

# 2. Train
training_result = model.train()

# 3. Save/report
model.save()
```

The resulting flow is:

``` text
flowshop_sim
     │
     ├── scenarios/current/data/executions.xlsx
     ├── scenarios/current/data/orders.xlsx
     │
     ▼
prepare_training_data()
     │
     ├── validate
     └── replay
           │
           ├── switch_df
           ├── routing_df
           ├── station_queue_df
           └── global_queue_df
                 │
                 ▼
              train()
                 │
        ┌────────┼───────────┐
        ▼        ▼           ▼
      Switch   Routing    Dispatch
                            │
                     ┌──────┴──────┐
                     ▼             ▼
                  Station        Global
                     │             │
                 Champion      Champion
                 Challenger    Challenger
                     │             │
                     └──────┬──────┘
                            ▼
                       model bundles
                            │
                            ▼
                     model.load()
                            │
                            ▼
                     inference.json
                            │
                            ▼
                      model.decide()
```

------------------------------------------------------------------------

# 25. Runtime inspection example

Before sending an inference payload, inspect what was actually trained:

``` python
model.load()

workers = model.get_modeled_workers()
stations = model.get_modeled_stations()

print("Workers:", workers)
print("Stations:", stations)

print("Switch features:", model.get_trained_features(stage="switch"))

print("Routing features:", model.get_trained_features(stage="routing"))

for worker in workers:
    print(
        f"Dispatch features for {worker}:",
        model.get_trained_features(stage="dispatch", scope_key=worker),
    )
```

This gives the runtime information needed to format the inference input
correctly.

------------------------------------------------------------------------

# 26. Evaluation and results

The pipeline does not only return a final selected order.

It also produces evaluation information.

For dispatch, the result contains:

``` text
station_scored_df
global_scored_df
station_evaluation
global_evaluation
dispatch_model_selection
dispatch_gbm_importance
```

Station dispatch is evaluated using:

``` text
teacher-forcing performance
end-to-end performance
propagation error
```

Teacher forcing evaluates the downstream decision using the historical
upstream state.

End-to-end evaluation uses the previous predicted switch/routing
outcome.

This matters because a dispatch model can look good when it is given the
correct station, but the complete control chain can still fail if switch
or routing sends the worker somewhere else.

The propagation error shows this difference.

Global dispatch has a direct champion/challenger comparison.

------------------------------------------------------------------------

# 27. Performance report

`model.save()` calls the reporting layer after the learning results
already exist.

The report combines:

``` text
manifest
replay result
switch result
routing result
dispatch result
```

The report contains information such as:

-   data profile
-   data quality
-   switch results
-   routing results
-   dispatch model selection
-   model feature importance
-   champion/challenger results
-   physics equations and coefficients when available
-   training/evaluation information

Reporting is downstream of the actual learning. A reporting problem
should not be confused with a failed model-training stage.

------------------------------------------------------------------------

# 28. Important rules when adding a new project

When using this control model with a new dataset:

1.  Create the project under `projects/<project_name>/`.
2.  Put the current scenario input files under
    `scenarios/current/data/`.
3.  Use `executions.xlsx` and `orders.xlsx`.
4.  Make sure the required execution/order columns are available.
5.  Run `prepare_training_data()` first.
6.  Check the replay outputs before training.
7.  Make sure there are genuine multi-candidate decisions.
8.  Let the configured minimum decision thresholds control whether a
    worker/station is trainable.
9.  Train with `model.train()`.
10. Enable `include_challengers=True` when PINN challenger results are
    required.
11. Save the resulting model bundles.
12. Load the bundles before inference.
13. Use `get_trained_features()` instead of guessing the inference
    schema.
14. Use `get_modeled_workers()` and `get_modeled_stations()` instead of
    hard-coding model scopes.
15. Validate the inference dataframe before scoring.
16. Put `inference.json` under the project's `models/twin/` directory
    when using the current `main.py` test flow.

------------------------------------------------------------------------

# 29. What not to do

Do not build the project around the old API/service flow.

The current entry point is:

``` text
main.py
```

The current architecture is:

``` text
LearnedControlModel
        ↓
ControlModel contract
        ↓
prepare_training_data()
        ↓
train()
        ↓
save()/load()
        ↓
decide()
```

Do not:

-   hard-code feature order in inference
-   hard-code worker IDs
-   hard-code station IDs
-   retrain during inference
-   bypass the saved scalers
-   use a different enrichment process at inference
-   compare routing Decision N directly with dispatch Decision N
-   assume that a missing switch model means the worker stayed
-   assume that every worker has enough data to train
-   assume that every station has enough dispatch decisions to train
-   silently replace the champion with the challenger

The base helpers and saved bundles exist to keep the training and
inference contracts aligned.

------------------------------------------------------------------------

# 30. In short

The control model is now a normal Python model implementation rather
than an API-driven service.

The main pieces are:

``` text
config.py
    ↓
learning settings + feature definitions

control_model.py
    ↓
base contract + shared helpers

main.py
    ↓
main orchestrator

data_validation.py
    ↓
clean raw inputs

replay.py
    ↓
reconstruct decision context

switch_pipeline.py
    ↓
worker stay/move model

routing_pipeline.py
    ↓
worker destination model

dispatch_pipeline.py
    ↓
station/global order ranking

dispatch_models.py
    ↓
ranking architectures + training

dispatch_physics.py
    ↓
physics discovery for PINN challenger

reporting.py
    ↓
results and performance workbook
```

The central idea is:

``` text
Raw production history
        ↓
reconstruct what decisions were made
        ↓
learn the decision policy
        ↓
save the policy as bundles
        ↓
load the bundles
        ↓
give the model correctly formatted current candidates
        ↓
make the control decision
```

The `ControlModel` contract keeps this interface stable, while `main.py`
owns the actual implementation of the learning and runtime control flow.
