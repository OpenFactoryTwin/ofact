from enum import Enum

# avoid circular imports
PreprocessingParametersFrom = Enum("PreprocessingParametersFrom", "FILE DATASET")
DataSources = Enum("DataSources", "DIGITAL_TWIN_MODEL DATASET ADDITIONAL_DATASETS")
