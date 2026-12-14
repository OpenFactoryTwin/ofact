<!-- This file was developed with AI assistance. -->
# generation_and_integration/

> **OFacT · Data Integration — Stage 3: Generation & Integration**

Creates a new StateModel from event-log structured data (*generation*) or updates an
existing one (*integration*). Both derive from the same bases:
`sm_model_creation_and_update.StateModelCreationAndUpdate` and
`data_integration/sm_object_handling.StateModelObjectHandling`.

| Folder | Classes | Purpose |
|--------|---------|---------|
| `generation/` | `StateModelCreation`, `StateModelObjectGeneration` | Generate a StateModel from the data sources (former `env/auto_model_generation/`, ADR 0047). |
| `integration/` | `StateModelUpdate`, `StateModelObjectProvision` | Update an existing StateModel. |

The pipelines live in `data_integration/pipeline/environment.py`:
`AutoModelGenerationPipeline` (generation) and `DataIntegrationPipeline` (integration).

**Generation** (from the former Auto Model Generation README, still in development):
generates a Digital Twin StateModel from the available production and/or logistics data.
Expected are event-log structured data that specify the process / activity, the execution
timestamp and the participating entities (resources and parts).

---

> **Note (T-0268):** the following sections describe the *preprocessing* stage (an older,
> longer variant of `preprocessing/README.md`); they are misplaced here and kept until
> they are reconciled with that README.

## Preprocessing (misplaced, see note)

> **OFacT · Data Integration — Stage 2: Preprocessing**  
> Apache License 2.0

## Overview

The `preprocessing/` package transforms raw, source-specific data into a
cleaned, internally standardised event-log `DataFrame` consumed by the
downstream **Generation & Integration** stage.

All transformation behaviour is driven by `DataEntryMapping` objects —
one per relevant column — which act as the **single source of truth** for
renaming, filtering, merging, and enriching data across every pipeline stage.

### Execution Order

```
DataAdapter  ──►  RawDataPreprocessor  ──►  EventLogStandardization
    ──►  EventLogPreprocessing  ──►  Aggregator  ──►  SubtypeClassification
```

---

## Folder Structure

```
preprocessing/
├── main.py                          # Preprocessing orchestrator + SourceDataProcessing
├── data_entry_mapping.py            # DataEntryMapping, Filter, FilterOptions, EntryType
│
├── adapter/
│   ├── table.py                     # XLSXAdapter, CSVAdapter, MSSQLAdapter, AdapterMapper
│   └── unstructured.py              # DocumentAdapter — passive loader (PDF, Word, Markdown)
│
├── standardization/
│   ├── event_log_standard.py        # OFacT event-log vocabulary (enums)
│   └── standardization.py           # EventLogStandardization
│
├── preprocessing/
│   ├── raw_preprocessing.py         # Source-specific column transforms + datetime row filter
│   └── preprocessing.py             # Clean / drop mandatory-NaN / filter / merge
│
├── aggregation/
│   └── aggregantion.py              # Aggregator — cross-source joins via identification keys
│
└── classification/
    └── subtype_classification.py    # Post-aggregation row-wise subtype classification
```

---

## Pipeline Stage Overview

| # | Class                                                            | Input                       | Responsibility                                                                                     |
|---|------------------------------------------------------------------|-----------------------------|----------------------------------------------------------------------------------------------------|
| 1 | `XLSXAdapter` · `CSVAdapter` · `MSSQLAdapter`                    | File / DB                   | Pure I/O — load raw source into `DataFrame`                                                        |
| 2 | `SpreadsheetRawDataPreprocessor` · `DatabaseRawDataPreprocessor` | Raw `DataFrame`             | Column transforms (`ffill`, timedelta), name normalisation, datetime row filter                    |
| 3 | `EventLogStandardization`                                        | Normalised `DataFrame`      | Rename external columns → OFacT internal schema                                                    |
| 4 | `EventLogPreprocessing`                                          | Standardised `DataFrame`    | Drop near-empty rows, replace values, drop mandatory-NaN rows, apply filters, merge Toggle columns, group similar values (`GROUP_VALUES` / `GROUP_VALUES_EMBEDDING`) |
| 5 | `Aggregator`                                                     | Per-source `DataFrame` dict | Cross-source left-joins via `identification` / `reference_identification`                          |
| 6 | `SubtypeClassification`                                          | Merged `DataFrame` dict     | Row-wise subtype refinement for `CLASSIFY_SUBTYPE`-marked columns                                  |

---

## Core Concepts

### `DataEntryMapping` — Single Source of Truth

`DataEntryMapping` represents a column (or a logical role of a column) in a
source file. Every pipeline stage receives the same mapper list, so all
renaming, filtering, merging, and static-value rules live in one place.

```python
from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
```

#### Constructor Parameters

| Parameter                       | Type                         | Default | Description                                                                                       |
|---------------------------------|------------------------------|---------|---------------------------------------------------------------------------------------------------|
| `external_name`                 | `str`                        | —       | Column name in the raw data source                                                                |
| `identification`                | `int` or `None`              | `None`  | Unique ID; auto-incremented from class counter if `None`                                          |
| `reference_identification`      | `int` or `None`              | `None`  | Links to another mapping's `identification`; drives `Aggregator` joins                            |
| `correlated_entry_ids`          | `list[int]` or `None`        | `[]`    | Reserved for future correlation logic                                                             |
| `state_model_class`             | `str` or `None`              | `None`  | OFacT entity class token, e.g. `"StationaryResource'"`                                            |
| `state_model_attribute`         | `str` or `None`              | `None`  | OFacT attribute token, e.g. `"executed_start_time"`                                               |
| `handling`                      | `str` or `None`              | `None`  | Entry handling type, e.g. `"Toggle"`                                                              |
| `mandatory`                     | `bool`                       | `False` | If `True`, rows with NaN in this column are dropped in preprocessing                              |
| `combination_part`              | `tuple[int, bool]` or `None` | `None`  | `(order_index, required)` — join multiple columns into one concatenated column                    |
| `splitting_element`             | `tuple[str, int]` or `None`  | `None`  | Splitting rule (reserved)                                                                         |
| `replacing`                     | `tuple`                      | `None`  | `(old_value, new_value)` — always provide; use `(None, None)` as a no-op                          |
| `time_filter`                   | `str` or `None`              | `None`  | Group key for datetime range filtering in raw preprocessing                                       |
| `filter`                        | `Filter` or `None`           | `None`  | `Filter` object applied after standardisation                                                     |
| `value`                         | `any`                        | `None`  | Static value for columns absent from the source; `"INDIVIDUAL_VALUE"` → per-row unique ID strings |
| `special_handling`              | `list` or `None`             | `None`  | Tokens: `"ffill"`, `"+pd.Timedelta(...)"`, `"CLASSIFY_SUBTYPE"`, `"GROUP_VALUES"`, `"GROUP_VALUES_EMBEDDING"` or `{"GROUP_VALUES_EMBEDDING": {...}}` |
| `required_for_model_generation` | `bool`                       | `False` | Whether this column is required in `MODEL_GENERATION` mode                                        |
| `required_for_data_integration` | `bool`                       | `False` | Whether this column is required in `DATA_INTEGRATION` mode                                        |

> **Note:** `identification` uses a class-level counter (`DataEntryMapping.next_id`).
> Auto-incremented values start at `0` and increment globally across all instances.
> Explicitly set values do **not** advance the counter.

#### Internal Column Name Schema

Generated by `get_new_column_name()`:

```
{state_model_class}[_{state_model_attribute}][_{handling}]_{identification}
```

| `state_model_class`     | `state_model_attribute` | `handling` | Result                                |
|-------------------------|-------------------------|------------|---------------------------------------|
| `"StationaryResource'"` | `None`                  | `None`     | `"StationaryResource'_0"`             |
| `None`                  | `"executed_start_time"` | `None`     | `"executed_start_time_3"`             |
| `"StationaryResource'"` | `"situated_in"`         | `None`     | `"StationaryResource'_situated_in_5"` |
| `"Order'"`              | `None`                  | `"Toggle"` | `"Order'_Toggle_2"`                   |

#### Key Methods

| Method                              | Returns                | Description                                                   |
|-------------------------------------|------------------------|---------------------------------------------------------------|
| `get_new_column_name()`             | `str`                  | Full internal standardised column name                        |
| `get_state_model_class_attribute()` | `str`                  | Class + attribute part without the trailing ID                |
| `get_extern_name()`                 | `str`                  | External source column name                                   |
| `get_value()`                       | `any`                  | Configured static value                                       |
| `filter_required()`                 | `bool`                 | `True` if a `Filter` is attached                              |
| `execute_filter(df)`                | `pd.DataFrame`         | Delegates to the attached `Filter.filter()`                   |
| `handle_entry_type(df)`             | `(pd.DataFrame, bool)` | Applies entry handling (Toggle); returns `(df, merge_flag)`   |
| `required(mode)`                    | `bool` or `None`       | Whether this mapping is required for the given `PipelineType` |
| `is_classified_subtype()`           | `bool`                 | `True` if `"CLASSIFY_SUBTYPE"` is in `special_handling`       |
| `is_value_grouping()`               | `bool`                 | `True` if `"GROUP_VALUES"` is in `special_handling`            |
| `is_value_grouping_embedding()`     | `bool`                 | `True` if `"GROUP_VALUES_EMBEDDING"` is in `special_handling` |
| `get_value_grouping_parameters()`   | `dict`                 | Parameters of `"GROUP_VALUES_EMBEDDING"`; `{}` if absent      |

#### `combination_part` — Multi-Column Concatenation

When multiple mappings share the same `state_model_class_attribute` and have
`combination_part` set, they are concatenated space-joined into the first
column during standardisation.

```python

### "Machine Number" lives in two columns: prefix + number

DataEntryMapping(external_name="MachinePrefix", ..., combination_part=(0, True)),
DataEntryMapping(external_name="MachineNumber", ..., combination_part=(1, False)),

### → result: "CNC 01"  (prefix at index 0, number at index 1)

```

The `bool` in `combination_part` marks the column as *required*: if its value
is NaN, the entire combined row is set to NaN.

---

### `Filter`

Applies one or more column-level filter conditions to a DataFrame.

```python
from ofact.env.data_integration.preprocessing.data_entry_mapping import (
    Filter,
    FilterOptions,
)

f = Filter(
    settings={
        frozenset(["Machine"]): (FilterOptions.IN_LIST, ["CNC_01", "CNC_02"]),
    }
)

### Attach to a DataEntryMapping:

DataEntryMapping(..., filter=f)
```

`Filter` resolves column names via the attached `DataEntryMapping`
(internal name lookup through `get_new_column_name()`).

Multiple columns in one `frozenset` key are combined with **OR**.
Multiple `settings` entries are applied sequentially (**AND** semantics).

#### `FilterOptions`

| Option         | Condition                                 |
|----------------|-------------------------------------------|
| `DATE_RANGE`   | `parameters[0] <= value <= parameters[1]` |
| `REGEX`        | `str.contains(pattern, regex=True)`       |
| `CONTAINS`     | `str.contains(substring)`                 |
| `EXACT_MATCH`  | `value == parameters[0]`                  |
| `GREATER_THAN` | `value > parameters[0]`                   |
| `LESS_THAN`    | `value < parameters[0]`                   |
| `IN_LIST`      | `value in parameters`                     |
| `NOT_IN_LIST`  | `value not in parameters`                 |
| `START_WITH`   | `str.startswith(parameters[0])`           |
| `ENDS_WITH`    | `str.endswith(parameters[0])`             |

#### `EntryType`

| Member   | `.value`   | Description                                                                                                                                                                                               |
|----------|------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `TOGGLE` | `"Toggle"` | Non-NaN values in the column are replaced by the `external_name` string of the mapping. The column is then merged with other Toggle columns sharing the same OFacT target during `EventLogPreprocessing`. |

---

## Event Log Standard — Enums (`event_log_standard.py`)

All enums inherit `EventLogStandard` and expose two extra attributes:
`.string` (token used in internal column names) and `.description`.

### `EventLogStandardClasses`

| Member                    | `.string`                  | Description                                     |
|---------------------------|----------------------------|-------------------------------------------------|
| `ORDER`                   | `"Order'"`                 | Order identifier                                |
| `CUSTOMER`                | `"Customer'"`              | Customer identifier                             |
| `FEATURE`                 | `"Feature'"`               | Feature identifier                              |
| `PROCESS_EXECUTION`       | `"ProcessExecution'"`      | Process execution event                         |
| `PROCESS`                 | `"Process'"`               | Process (may be derived via `CLASSIFY_SUBTYPE`) |
| `VALUE_ADDED_PROCESS`     | `"ValueAddedProcess'"`     | Value-adding process (subtype of `Process`)     |
| `STATIONARY_RESOURCE`     | `"StationaryResource'"`    | Fixed resource — machine, workstation           |
| `NON_STATIONARY_RESOURCE` | `"NonStationaryResource'"` | Mobile resource — worker, AGV                   |
| `PART`                    | `"Part'"`                  | Part instance                                   |
| `PART_TYPE`               | `"PartType'"`              | Part type identifier                            |
| `ENTITY_TYPE`             | `"EntityType'"`            | Generic entity type                             |
| `EVENT_TYPE`              | `"EventType'"`             | Event type (TODO: should be an attribute)       |

Attributes are grouped by domain object (ADR 0060); `EVENT_LOG_ATTRIBUTE_CLASSES`
lists every attribute class and `attribute_from_string` resolves a member name across
them.

### `EventLogProcessExecutionAttributes`

| Member                 | `.string`                | Description                                      |
|------------------------|--------------------------|--------------------------------------------------|
| `PROCESS`              | `"process"`              | Process of an execution                          |
| `EVENT_TIME_SINGLE`    | `"event_time_single"`    | Single event timestamp (used XOR with start/end) |
| `EVENT_TIME_TRACE`     | `"event_time_trace"`     | Trace timestamp (used OR with start/end)         |
| `EXECUTION_START_TIME` | `"executed_start_time"`  | Execution start (used XOR with single time)      |
| `EXECUTION_END_TIME`   | `"executed_end_time"`    | Execution end (used XOR with single time)        |
| `EVENT_TYPE`           | `"event_type"`           | Type of the process execution event              |
| `CONNECTED_PROCESS_EXECUTION` | `"connected_process_execution"` | Counterpart execution (ACTUAL -> PLAN) |
| `ORIGIN`               | `"origin"`               | Origin resource identifier                       |
| `DESTINATION`          | `"destination"`          | Destination resource identifier                  |
| `MAIN_RESOURCE`        | `"main_resource"`        | Main resource of the execution                   |
| `RESULTING_QUALITY`    | `"resulting_quality"`    | Quality of the execution result                  |

### `EventLogEntityAttributes`

| Member        | `.string`       | Description                 |
|---------------|-----------------|-----------------------------|
| `ENTITY_TYPE` | `"entity_type"` | Entity type                 |
| `SITUATED_IN` | `"situated_in"` | Reference / parent resource |

### `EventLogGeneralAttributes`

| Member                 | `.string`                | Description                                     |
|------------------------|--------------------------|-------------------------------------------------|
| `INDIVIDUAL_ATTRIBUTE` | `"Individual Attribute"` | Individual attribute, usable for every object   |

### `EventLogOrderAttributes`

| Member                  | `.string`                 |
|-------------------------|---------------------------|
| `ORDER_DATE`            | `"order_date"`            |
| `RELEASE_DATE_PLANNED`  | `"release_date_planned"`  |
| `RELEASE_DATE_ACTUAL`   | `"release_date_actual"`   |
| `DELIVERY_DATE_PLANNED` | `"delivery_date_planned"` |
| `DELIVERY_DATE_ACTUAL`  | `"delivery_date_actual"`  |
| `PRODUCT_CLASSES`       | `"product_classes"`       |

### `EventLogResourceAttributes`

| Member     | `.string`    |
|------------|--------------|
| `POSITION` | `"position"` |
| `WIDTH`    | `"width"`    |
| `LENGTH`   | `"length"`   |

### `EventLogSpecialHandling`

Tokens placed in `DataEntryMapping.special_handling` to activate specific
pipeline behaviours.

| Member             | `.string`            | Stage                            | Effect                                                                                                    |
|--------------------|----------------------|----------------------------------|-----------------------------------------------------------------------------------------------------------|
| `FFILL`            | `"ffill"`            | `SpreadsheetRawDataPreprocessor` | Forward-fill NaN values in the source column before standardisation                                       |
| `TIMEDELTA`        | `"timedelta"`        | `SpreadsheetRawDataPreprocessor` | Shift a datetime column by an offset — token must be the full expression, e.g. `"+pd.Timedelta('30min')"` |
| `CLASSIFY_SUBTYPE` | `"CLASSIFY_SUBTYPE"` | `SubtypeClassification`          | Row-wise subtype refinement after aggregation; without this token the mapped default class is kept        |
| `GROUP_VALUES` | `"GROUP_VALUES"` | `EventLogPreprocessing` | Group lexically similar values to a canonical representative via difflib (`ValueGrouper`); bare token only, no model, no `[embeddings]` extra |
| `GROUP_VALUES_EMBEDDING` | `"GROUP_VALUES_EMBEDDING"` | `EventLogPreprocessing` | Group semantically similar values via sentence-transformers (`EmbeddingValueGrouper`); bare token or parameterized `{"GROUP_VALUES_EMBEDDING": {...}}`; requires the `[embeddings]` extra |

### `EventLogStandardHandling`

| Member             | `.string`                        | Description                                                                   |
|--------------------|----------------------------------|-------------------------------------------------------------------------------|
| `NUMBER`           | `"Number of Referenced Objects"` | Number of referenced objects associated                                       |
| `TOGGLE`           | `"Toggle"`                       | Toggle field; combined with other elements                                    |
| `INDIVIDUAL_VALUE` | `"INDIVIDUAL_VALUE"`             | Column value is individualised per row (e.g. part instances from a part type) |

### Helper Functions

| Function                         | Returns     | Description                                                        |
|----------------------------------|-------------|--------------------------------------------------------------------|
| `get_standard_classes()`         | `list[str]` | Names of all `EventLogStandardClasses` members                     |
| `get_all_standard_attributes()`  | `list[str]` | Names of all attribute enum members (all attribute enums combined) |
| `get_handling_options()`         | `list[str]` | Names of all `EventLogStandardHandling` members                    |
| `get_special_handling_options()` | `list[str]` | Names of all `EventLogSpecialHandling` members                     |

---

## Module Reference

### `adapter/table.py`

Pure I/O adapters — no transformations, no filtering.
All column transforms and row filters are handled by `RawDataPreprocessor`.

#### `DataAdapter` (abstract base)

```python
class DataAdapter:
    external_source_path: str
    data_entry_mappings: dict
    settings: Optional[dict]

    def get_data(self, start_datetime, end_datetime) -> pd.DataFrame: ...

    def _create_dataframe(
        self, start_datetime, end_datetime
    ) -> pd.DataFrame: ...  # abstract
```

#### `XLSXAdapter`

Reads a `.xlsx` file into a DataFrame.
No filtering — handled downstream by `SpreadsheetRawDataPreprocessor`.

```python
adapter = XLSXAdapter(
    external_source_path="data/shop_floor.xlsx",
    data_entry_mappings=mappers,
    settings={"sheet_name": "Executions", "skiprows": 2},
)
```

| `settings` key | Type            | Default     | Description                   |
|----------------|-----------------|-------------|-------------------------------|
| `sheet_name`   | `str` or `None` | first sheet | Excel sheet to read           |
| `skiprows`     | `int` or `None` | `None`      | Number of header rows to skip |

#### `CSVAdapter`

Reads a `.csv` file with automatic delimiter detection via `find_delimiter()`.

```python
adapter = CSVAdapter(
    external_source_path="data/shop_floor.csv",
    data_entry_mappings=mappers,
)
```

#### `find_delimiter(filename: str) -> str`

Sniffs the first 5 000 characters of a CSV file using `csv.Sniffer` to
detect the delimiter (`,`, `;`, `\t`, etc.).

#### `MSSQLAdapter`

Executes a stored procedure against a Microsoft SQL Server and returns the
result as a DataFrame. The `pyodbc` connection is established **once** and
stored as a **class-level variable** — shared across all instances.

```python
adapter = MSSQLAdapter(
    external_source_path="dbo.usp_GetExecutions",  # stored procedure name
    data_entry_mappings=mappers,
)
```

Credentials are read from environment variables (optionally via `.env`):

| Variable           | Required        | Description                                |
|--------------------|-----------------|--------------------------------------------|
| `DB_DRIVER`        | yes             | ODBC driver string                         |
| `DB_SERVER`        | yes             | Server address                             |
| `DB_DB_NAME`       | yes             | Database name                              |
| `DB_USE_WIN_AUTH`  | no              | `"true"` or `"1"` → Windows Authentication |
| `DB_AUTH_USER`     | if not Win Auth | SQL login user                             |
| `DB_AUTH_PASSWORD` | if not Win Auth | SQL login password                         |

The stored procedure receives two datetime arguments formatted as `DD.MM.YYYY HH:MM:SS`.

#### `AdapterMapper` *(deprecated)*

Legacy enum-to-class registry. Use `AdapterToRawPreprocessorMapper` in
`raw_preprocessing.py` for all new code.

---

### `adapter/unstructured.py`

#### `DocumentAdapter`

Passive loader for unstructured sources. Returns raw `str`.
A `KnowledgeExtractor` must post-process the output before it can be used
in the pipeline.

```python
doc = DocumentAdapter("docs/process_description.pdf")
text = doc.load()  # → str

doc.source_identifier  # → str path of the loaded file
```

| File suffix      | Backend library          |
|------------------|--------------------------|
| `.md`            | `pathlib.Path.read_text` |
| `.pdf`           | `pypdf.PdfReader`        |
| `.docx` / `.doc` | `python-docx`            |

---

### `standardization/standardization.py`

#### `EventLogStandardization`

Renames external column names to OFacT-internal names based on the configured mappers.

```python
standardizer = EventLogStandardization(data_entry_mappers)
std_df, static_refs = standardizer.standardize(raw_df)
```

**`standardize(event_log_df, standardized_table_path, store) → (pd.DataFrame, list)`**

| Step | Action                                                                                                                                           |
|------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | Rename: `external_name` → `get_new_column_name()` for each mapper whose `external_name` is present in the DataFrame                              |
| 2    | Collect `(intern_name, value)` tuples for columns **absent** from the DataFrame (static refinements — applied later in `_apply_post_processing`) |
| 3    | Merge `combination_part` column sets into their first column (`_merge_columns`)                                                                  |
| 4    | Validate that at least one time column is present; parse all standard time columns to `datetime64` (`_handle_times`)                             |

Returns:

- `pd.DataFrame` — the standardised event log with OFacT internal column names
- `list[tuple[str, any]]` — static refinements: `[(intern_name, value), ...]`

**Module-level helpers**

| Function                                        | Description                                                                                       |
|-------------------------------------------------|---------------------------------------------------------------------------------------------------|
| `_merge_columns(event_log, intern_name_mapper)` | Finds all mappings with `combination_part` set and delegates each group to `_merge_column_set`    |
| `_merge_column_set(event_log_extract, entries)` | Sorts columns by `combination_part[0]`, space-joins row-wise, writes result into the first column |
| `_handle_times(event_log)`                      | Iterates the four standard time-column names; parses each to `datetime64` via `pd.to_datetime`    |
| `_check_event_time_available(columns)`          | Prints a warning if no time column is found — does not raise                                      |

---

### `preprocessing/raw_preprocessing.py`

Source-specific preprocessing **after** the adapter and **before**
standardisation. Each data source category has its own implementation.

#### `RawDataPreprocessor` (abstract base)

```python
preprocessor.preprocess(raw_df, start_datetime, end_datetime) -> pd.DataFrame

### internally calls:

### 1. _apply_column_transformations(df)   ← abstract

### 2. _normalize_column_names(df)         ← default: no-op

### 3. _filter_rows(df, start, end)        ← abstract

```

#### `SpreadsheetRawDataPreprocessor`

Used by `XLSXAdapter` and `CSVAdapter`.

**`_apply_column_transformations(df)`**

Iterates `special_handling` tokens per mapper:

| Token                  | Behaviour                                                                |
|------------------------|--------------------------------------------------------------------------|
| `"ffill"`              | `df[col].ffill()` — propagate last valid value forward                   |
| `"+pd.Timedelta(...)"` | `df[col] + eval(token[1:])` — shift datetime column by a positive offset |
| `"-pd.Timedelta(...)"` | `df[col] - eval(token[1:])` — shift datetime column by a negative offset |

Fuzzy column-name matching: if `external_name` is not found exactly, the
method searches for a column whose name contains all space-separated
substrings of `external_name` and uses the first match.

**`_normalize_column_names(df)`**

Replaces `\n` characters with spaces in all column names
(common in multi-line Excel headers).

**`_filter_rows(df, start_datetime, end_datetime)`**

Builds two lookup dicts from the mapper list:

| Dict                    | Key                   | Value                  |
|-------------------------|-----------------------|------------------------|
| `allowed_rows_settings` | `mapping.mandatory`   | `[external_name, ...]` |
| `time_filters`          | `mapping.time_filter` | `[external_name, ...]` |

Then calls `_get_partial_dataframe` for each time-filter column and
intersects the resulting index sets with mandatory-column non-NaN indexes.

#### `DatabaseRawDataPreprocessor`

Used by `MSSQLAdapter`. Both `_apply_column_transformations` and
`_filter_rows` are pass-throughs — all filtering is done server-side by the
stored procedure.

#### `AdapterToRawPreprocessorMapper`

Registry mapping adapter class → preprocessor class.

```python
preprocessor = AdapterToRawPreprocessorMapper.get_preprocessor(adapter_instance)

### To add a new source type:

AdapterToRawPreprocessorMapper._registry[MyNewAdapter] = MyNewRawPreprocessor
```

| Adapter        | Preprocessor                     |
|----------------|----------------------------------|
| `XLSXAdapter`  | `SpreadsheetRawDataPreprocessor` |
| `CSVAdapter`   | `SpreadsheetRawDataPreprocessor` |
| `MSSQLAdapter` | `DatabaseRawDataPreprocessor`    |

**Module-level helper: `_get_partial_dataframe`**

```python
_get_partial_dataframe(
    df, start_datetime, end_datetime, column, allowed_rows_settings
) -> list[index_label]
```

Returns index labels of rows where `column` falls within `[start_datetime, end_datetime]`.
Rows with NaN in `column` are **included** if `column` is not part of any mandatory group
in `allowed_rows_settings` (retains planned / not-yet-timestamped entries).

---

### `preprocessing/preprocessing.py`

#### `EventLogPreprocessing`

Cleans and transforms a standardised event log into its final preprocessed form.

```python
preprocessor = EventLogPreprocessing(data_entry_mappers)
cleaned_df = preprocessor.preprocess(std_df)
```

**`preprocess(event_log, preprocessed_table_path, store) → pd.DataFrame`**

| Step | Action                                                                                                                                              |
|------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | `dropna(thresh=1)` — remove rows with zero non-NaN values                                                                                           |
| 2    | `_clean_dataframe` — apply `replacing` rules from each mapper                                                                                       |
| 3    | Per mapper: if `mandatory=True`, drop rows where the column is NaN                                                                                  |
| 4    | Per mapper: if `filter_required()`, apply the attached `Filter`                                                                                     |
| 5    | Per mapper: `handle_entry_type` — Toggle columns replace cell values with `external_name`                                                           |
| 6    | Merge Toggle columns sharing `(reference_identification, state_model_class, state_model_attribute)` using `combine_first`; remove redundant columns |
| 7    | `_apply_value_grouping` — per mapper flagged via `is_value_grouping()` / `is_value_grouping_embedding()`: group similar values to a canonical representative; both tokens on one column raise `ValueError` |

**`_clean_dataframe(raw_data_df) → pd.DataFrame`**

For each mapper with a non-trivial `replacing` tuple:

- `old_value == new_value` → skip (no-op)
- `old_value is None` → treated as `np.nan` for DataFrame compatibility
- Applies `df[col].replace(old_value, new_value)` in-place

---

### `aggregation/aggregantion.py`

#### `JoinPlan`

Dataclass describing a single pandas merge operation.

| Field          | Type                   | Description                                                                      |
|----------------|------------------------|----------------------------------------------------------------------------------|
| `left_source`  | `SourceDataProcessing` | Dimension (referenced) source — owns `identification = X`                        |
| `right_source` | `SourceDataProcessing` | Fact (referencing) source — owns `reference_identification = X`                  |
| `left_col`     | `str`                  | Internal join-key column name in the left DataFrame                              |
| `right_col`    | `str`                  | Internal join-key column name in the right DataFrame                             |
| `shared_id`    | `int`                  | The `identification` / `reference_identification` value that links both mappings |

#### `Aggregator`

Enriches fact sources with dimension data via pandas merges driven entirely
by mapper configuration.

```python
aggregator = Aggregator(
    source_specific_modules,
    how="left",
    conflict_resolution="right_wins",
    drop_redundant_key=True,
    deduplicate_on_right_key=False,
)
result = aggregator.aggregate(sources_preprocessed_event_logs)
```

**Constructor Parameters**

| Parameter                  | Type                                        | Default        | Description                                                                                            |
|----------------------------|---------------------------------------------|----------------|--------------------------------------------------------------------------------------------------------|
| `how`                      | `"left"`, `"inner"`, `"outer"` or `"right"` | `"left"`       | pandas merge strategy — `"left"` recommended to avoid losing execution events                          |
| `conflict_resolution`      | `"right_wins"` or `"left_wins"`             | `"right_wins"` | On column name collision: the winning side keeps the original name; the other gets the `"_ref"` suffix |
| `drop_redundant_key`       | `bool`                                      | `True`         | Drop the dimension join-key column after merge (it mirrors the fact key)                               |
| `deduplicate_on_right_key` | `bool`                                      | `False`        | Deduplicate the dimension side before merging to prevent row fan-out                                   |

**Join detection logic**

- Source A: mapping with `identification = X`
- Source B: mapping with `reference_identification = X`
- → B (fact) is enriched with new columns from A (dimension) via left-join

Only **explicitly set** `reference_identification` values trigger join detection —
auto-incremented IDs cannot accidentally match.

**Methods**

| Method                                                | Description                                                                           |
|-------------------------------------------------------|---------------------------------------------------------------------------------------|
| `check_execution_columns(logs)`                       | Returns `{source_name: [exec_col, ...]}` for sources with `ProcessExecution'` columns |
| `check_identification_overlaps()`                     | Returns `{(src_a, src_b): [shared_id, ...]}` for all cross-source id links            |
| `aggregate(logs)`                                     | Full pipeline: steps 1–3; returns enriched dict                                       |
| `_build_join_plan()`                                  | Constructs `JoinPlan` objects from the mapper registry; skips intra-source references |
| `_perform_merges(logs, plans)`                        | Applies all plans sequentially; enrichments accumulate on the fact DataFrame          |
| `_merge_pair(df_left, df_right, left_col, right_col)` | Single pandas merge with conflict resolution and optional key cleanup                 |

> **Enrichment chain support:** `_perform_merges` always reads the **current** result dict for the
> left (dimension) source. A chain like *C enriches A, then A enriches B* works correctly as long
> as the plans are ordered accordingly.

---

### `classification/subtype_classification.py`

#### `SubtypeClassification`

Row-wise subtype refinement on the **merged** event log — runs after
`Aggregator` and before `ObjectsCollection`.

Only columns whose mapper has `"CLASSIFY_SUBTYPE"` in `special_handling` are
processed. All other columns are untouched.

```python
classifier = SubtypeClassification(all_mappers)
logs = classifier.classify(sources_preprocessed_event_logs)
```

**Built-in strategies** (dispatched by `mapper.state_model_class`):

| Class                                                | Strategy             | Logic                                                                                                                                       |
|------------------------------------------------------|----------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `"Process'"` · `"ValueAddedProcess'"`                | `_classify_process`  | Groups rows by the process column; `origin == destination` for **all** rows in the group → `"ValueAddedProcess'"`, otherwise → `"Process'"` |
| `"StationaryResource'"` · `"NonStationaryResource'"` | `_classify_resource` | Placeholder — fills NaN with the mapped default class                                                                                       |

**Signals used by `_classify_process`**

| Signal            | Lookup criteria                                                            |
|-------------------|----------------------------------------------------------------------------|
| Process group key | `state_model_class=PROCESS.string`, `state_model_attribute=PROCESS.string` |
| Origin            | `state_model_attribute=ORIGIN.string`                                      |
| Destination       | `state_model_attribute=DESTINATION.string`                                 |
| Parts (optional)  | All columns with `state_model_class=PART.string`                           |

If any required signal column is missing, the strategy falls back to the
mapped default value and emits a `logger.warning`.

**Adding a new strategy:**

```python
### Signature: (self, df, mapper, col) -> pd.Series

classifier._strategies["MyClass'"] = my_strategy_fn
```

---

### `main.py`

#### `SourceDataProcessing`

Orchestrates the per-source pipeline: standardisation → preprocessing →
post-processing.

```python
module = SourceDataProcessing(
    standardization_module=EventLogStandardization,  # pass the class, not an instance
    preprocessing_module=EventLogPreprocessing,  # pass the class, not an instance
    data_entry_mapper=mappers,
    source_name="ShopFloor",
)
df = module.get_processed_data(raw_df)
```

Both module parameters are **classes** — they are instantiated internally per
call so each invocation operates on a fresh module state.

**`get_processed_data(event_log_df, ...) → pd.DataFrame`**

| Step | Internal method               | Action                                                                            |
|------|-------------------------------|-----------------------------------------------------------------------------------|
| 1    | `_get_standardized_event_log` | Instantiate `EventLogStandardization`; call `standardize()`                       |
| 2    | `_get_preprocessed_event_log` | Instantiate `EventLogPreprocessing`; call `preprocess()`                          |
| 3    | `_apply_post_processing`      | Apply static refinements; convert all `*time*` / `*date*` columns to `datetime64` |

**`_apply_post_processing` — static refinement rules**

| `value`                               | Behaviour                                                                                                   |
|---------------------------------------|-------------------------------------------------------------------------------------------------------------|
| Any value except `"INDIVIDUAL_VALUE"` | Fill the entire column with this constant                                                                   |
| `"INDIVIDUAL_VALUE"`                  | Generate `"{intern_name}_{row_index}"` per row — useful for individualising part instances from a part type |

#### `Preprocessing` (abstract orchestrator)

Top-level pipeline entry point. Inherits from `PipelineModule`.

```python
pipeline = Preprocessing(
    sources_adapters={module: adapter, ...},
    source_specific_modules=[module, ...],
)
logs = pipeline.get_preprocessed_event_logs(
    start_datetime=datetime(2024, 1, 15),
    end_datetime=datetime(2024, 1, 16),
    store_interim_results=False,
)
```

**`get_preprocessed_event_logs(start_datetime, end_datetime, store_interim_results)`**

| Step | Actor                                                    | Action                                                       |
|------|----------------------------------------------------------|--------------------------------------------------------------|
| 1    | `DataAdapter`                                            | Load raw data from the source                                |
| 2    | `AdapterToRawPreprocessorMapper` + `RawDataPreprocessor` | Source-specific column transforms + datetime row filter      |
| 3    | `SourceDataProcessing`                                   | Standardisation + preprocessing + post-processing per source |
| 4    | `Aggregator`                                             | Cross-source joins                                           |
| 5    | `SubtypeClassification`                                  | Row-wise subtype refinement                                  |

Returns `dict[SourceDataProcessing, pd.DataFrame]`.
Intermediate raw DataFrames are cached in `_last_raw_logs` for debugging.

---

## Walkthrough Example

### Scenario

A CNC shopfloor writes one row per execution to `shop_floor.csv`.
A master-data file maps each machine to its workshop area.

**`shop_floor.csv`**

```csv
OrderID,Machine,PartType,StartTime,EndTime
ORD-001,CNC_01,Bracket,2024-01-15 08:00:00,2024-01-15 08:30:00
ORD-001,CNC_01,Bracket,2024-01-15 08:30:00,2024-01-15 09:00:00
ORD-002,CNC_02,Housing,2024-01-15 09:00:00,2024-01-15 10:00:00
```

**`machine_master.csv`**

```csv
MachineID,Workshop
CNC_01,Area_A
CNC_02,Area_B
```

### Step 1 — Define `DataEntryMapping` objects

```python
from ofact.env.data_integration.preprocessing.data_entry_mapping import DataEntryMapping
from ofact.env.data_integration.preprocessing.standardization.event_log_standard import (
    EventLogStandardClasses as C,
    EventLogProcessExecutionAttributes as A,
    EventLogEntityAttributes as E,
)

NO_REPLACE = (None, None)  # always required; (None, None) = no-op

### ── Shop-floor mappers ─────────────────────────────────────────────────────

shop_floor_mappers = [
    DataEntryMapping(
        external_name="OrderID",
        state_model_class=C.ORDER.string,  # "Order'"
        mandatory=True,  # drop rows without OrderID
        replacing=NO_REPLACE,
        required_for_model_generation=True,
        required_for_data_integration=True,
    ),
    DataEntryMapping(
        external_name="Machine",
        state_model_class=C.STATIONARY_RESOURCE.string,  # "StationaryResource'"
        reference_identification=99,  # join key → master data id=99
        replacing=NO_REPLACE,
        required_for_model_generation=True,
        required_for_data_integration=True,
    ),
    DataEntryMapping(
        external_name="PartType",
        state_model_class=C.PART_TYPE.string,  # "PartType'"
        replacing=NO_REPLACE,
        required_for_model_generation=True,
    ),
    DataEntryMapping(
        external_name="StartTime",
        state_model_attribute=A.EXECUTION_START_TIME.string,  # "executed_start_time"
        time_filter="exec_time",
        replacing=NO_REPLACE,
        required_for_model_generation=True,
        required_for_data_integration=True,
    ),
    DataEntryMapping(
        external_name="EndTime",
        state_model_attribute=A.EXECUTION_END_TIME.string,  # "executed_end_time"
        mandatory=True,
        time_filter="exec_time",
        replacing=NO_REPLACE,
        required_for_model_generation=True,
        required_for_data_integration=True,
    ),
]

### ── Master-data mappers ────────────────────────────────────────────────────

master_mappers = [
    DataEntryMapping(
        external_name="MachineID",
        identification=99,  # explicit ID = Aggregator join key
        state_model_class=C.STATIONARY_RESOURCE.string,
        replacing=NO_REPLACE,
    ),
    DataEntryMapping(
        external_name="Workshop",
        state_model_class=C.STATIONARY_RESOURCE.string,
        state_model_attribute=E.SITUATED_IN.string,  # "situated_in"
        replacing=NO_REPLACE,
    ),
]
```

### Step 2 — Create adapters and source modules

```python
from ofact.env.data_integration.preprocessing.adapter.table import CSVAdapter
from ofact.env.data_integration.preprocessing.standardization.standardization import (
    EventLogStandardization,
)
from ofact.env.data_integration.preprocessing.preprocessing.preprocessing import (
    EventLogPreprocessing,
)
from ofact.env.data_integration.preprocessing.main import SourceDataProcessing

shop_floor_adapter = CSVAdapter(
    "shop_floor.csv", data_entry_mappings=shop_floor_mappers
)
master_adapter = CSVAdapter("machine_master.csv", data_entry_mappings=master_mappers)

shop_floor_module = SourceDataProcessing(
    standardization_module=EventLogStandardization,
    preprocessing_module=EventLogPreprocessing,
    data_entry_mapper=shop_floor_mappers,
    source_name="ShopFloor",
)
master_module = SourceDataProcessing(
    standardization_module=EventLogStandardization,
    preprocessing_module=EventLogPreprocessing,
    data_entry_mapper=master_mappers,
    source_name="MasterData",
)
```

### Step 3 — Run the pipeline

```python
from datetime import datetime
from ofact.env.data_integration.preprocessing.main import Preprocessing

pipeline = Preprocessing(
    sources_adapters={
        shop_floor_module: shop_floor_adapter,
        master_module: master_adapter,
    },
    source_specific_modules=[shop_floor_module, master_module],
)

result = pipeline.get_preprocessed_event_logs(
    start_datetime=datetime(2024, 1, 15),
    end_datetime=datetime(2024, 1, 16),
)

df = result[shop_floor_module]
print(df.columns.tolist())

### e.g. ["Order'_0", "StationaryResource'_1", "PartType'_2",

### "executed_start_time_3", "executed_end_time_4",

### "StationaryResource'_situated_in_5"]
```

### What Happens Internally

| Stage | Class                            | Action                                                                          | DataFrame state                                  |
|-------|----------------------------------|---------------------------------------------------------------------------------|--------------------------------------------------|
| 1     | `CSVAdapter`                     | Read `shop_floor.csv`                                                           | 3 rows × 5 original columns                      |
| 2     | `SpreadsheetRawDataPreprocessor` | Normalise column names; filter rows: `EndTime ∈ [2024-01-15, 2024-01-16]`       | ≤ 3 rows, 5 columns                              |
| 3     | `EventLogStandardization`        | Rename: `"OrderID"` → `"Order'_0"`, `"Machine"` → `"StationaryResource'_1"`, …  | 5 internal-name columns                          |
| 4     | `EventLogPreprocessing`          | Drop rows with NaN in `"Order'_0"` or `"executed_end_time_4"`                   | Only fully populated mandatory rows              |
| 5     | `Aggregator`                     | Detects `id=99 ↔ ref_id=99` → left-join MasterData on `"StationaryResource'_1"` | +1 column: `"StationaryResource'_situated_in_5"` |
| 6     | `SubtypeClassification`          | No `CLASSIFY_SUBTYPE` mapper present → no-op                                    | Unchanged                                        |

The resulting DataFrame carries OFacT-internal column names, all timestamps as
`datetime64`, and is ready for **Generation & Integration**.

---

## Extension Points

| What                       | Where                                                                                                                |
|----------------------------|----------------------------------------------------------------------------------------------------------------------|
| New source adapter         | Add class to `adapter/table.py`; register in `AdapterToRawPreprocessorMapper._registry`                              |
| New special-handling token | Add member to `EventLogSpecialHandling`; implement in `SpreadsheetRawDataPreprocessor._apply_column_transformations` |
| New subtype strategy       | Add entry to `SubtypeClassification._strategies`; signature `(self, df, mapper, col) -> pd.Series`                   |
| New filter type            | Add member to `FilterOptions`; add `_get_filter_condition_*` in `Filter` (both in `data_entry_mapping.py`)           |
| New OFacT attribute        | Add member to the appropriate `EventLogStandard*` enum in `standardization/event_log_standard.py`                    |
| New pipeline mode          | Add member to `PipelineType` in `config.py`; handle in `DataEntryMapping.required()`                                 |

---

## Optional Dependencies

| Package         | Required by                         | Install                     |
|-----------------|-------------------------------------|-----------------------------|
| `pyodbc`        | `MSSQLAdapter`                      | `pip install pyodbc`        |
| `python-dotenv` | `MSSQLAdapter` (`.env` credentials) | `pip install python-dotenv` |
| `pypdf`         | `DocumentAdapter` (PDF)             | `pip install pypdf`         |
| `python-docx`   | `DocumentAdapter` (Word)            | `pip install python-docx`   |

## Model generation (former `env/auto_model_generation`, ADR 0047)

The generation modules (`generation/state_model_creation.py`,
`generation/sm_object_generation.py`) generate a digital twin State Model from the
production and/or logistics data available. Expected are event log structured data that
specify the process, the execution timestamp and the participating entities (resources and
parts).
