from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from typing import Optional
import numpy as np
import joblib
from pathlib import Path
from tqdm import tqdm

from ofact.helpers import root_path_without_lib_name
from ofact.settings import ROOT_PATH


class BaseEnsembleModel:
    """
    Base class for ensemble models with common functionality.
    """

    def __init__(
        self, input_size: int, output_size: int = 1, model_path: Optional[str] = None
    ):
        self.input_size = input_size
        self.output_size = output_size
        self.model_path = model_path
        self.model = self._get_model()
        self.model_history = []

        if model_path is not None:
            self._load_model(model_path)

    def _get_model(self):
        """Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_model.")

    def _load_model(self, model_path: str):
        """Load a saved model."""
        complete_model_path = Path(root_path_without_lib_name(ROOT_PATH) + model_path)
        self.model = joblib.load(complete_model_path)

    def save_model(self, model_path: str):
        """Save the model."""
        complete_model_path = Path(root_path_without_lib_name(ROOT_PATH) + model_path)
        joblib.dump(self.model, complete_model_path)

    def perform_training(
        self,
        dataloader,
        epochs: int = 100,
        use_early_stopping: bool = False,
        early_stopping_threshold: float = 0,
        early_stopping_tolerance_epochs: int = 5,
    ):
        """
        Train the model on the given dataset.
        """
        X_all, y_all = [], []
        for batch, (X, y) in enumerate(
            tqdm(dataloader, desc="Preparing training data", leave=False)
        ):
            X_all.append(X.numpy() if hasattr(X, "numpy") else X)
            y_all.append(y.numpy() if hasattr(y, "numpy") else y)

        X_all = np.vstack(X_all)
        y_all = np.vstack(y_all)
        if y_all.ndim > 1:
            y_all = y_all.ravel()

        self.model.fit(X_all, y_all)
        return self.model

    def get_predicted_value(self, sample):
        return self._predict(sample).item()

    def _predict(self, sample):
        """Make a prediction for a sample."""
        if isinstance(sample, np.ndarray):
            sample = sample.astype(np.float32)
        elif hasattr(sample, "numpy"):
            sample = sample.numpy()

        if sample.ndim == 1:
            sample = sample.reshape(1, -1)

        return np.atleast_1d(self.model.predict(sample))

    def check_accuracy(self, loader):
        all_y = []
        all_preds = []

        for x, y in loader:
            x = x.numpy() if hasattr(x, "numpy") else x
            y = np.atleast_1d(y.numpy() if hasattr(y, "numpy") else y)

            predictions = self._predict(x)
            all_y.extend(y)
            all_preds.extend(predictions)

        all_y = np.array(all_y)
        all_preds = np.array(all_preds)

        return {
            "R2": r2_score(all_y, all_preds),
            "RMSE": np.sqrt(mean_squared_error(all_y, all_preds)),
            "NRMSE": self._normalized_root_mean_square_error(all_y, all_preds),
        }

    def _normalized_root_mean_square_error(self, y_true, y_pred):
        """Calculate normalized RMSE."""
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        y_range = np.max(y_true) - np.min(y_true)
        return rmse / y_range if y_range != 0 else 0


class RandomForestRegression(BaseEnsembleModel):
    """
    Random Forest regression model as a child class of the base class.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int = 1,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        use_bootstrap: bool = True,
        model_path: Optional[str] = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.use_bootstrap = use_bootstrap

        super().__init__(input_size, output_size, model_path)

    def _get_model(self):
        """Create the Random Forest model."""
        model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            bootstrap=self.use_bootstrap,
        )
        return model

    def describe_model(self):
        """Provide a description of the model."""
        description = (
            f"Input size: {self.input_size} Output size: {self.output_size}\n"
            f"n_estimators: {self.n_estimators} max_depth: {self.max_depth}\n"
            f"min_samples_split: {self.min_samples_split} min_samples_leaf: {self.min_samples_leaf}\n"
            f"Use bootstrap: {self.use_bootstrap}"
        )
        return description

    def get_init_parameters(self):
        # ToDo: should be an abstract method
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "use_bootstrap": self.use_bootstrap,
            "model_path": self.model_path,
        }


if __name__ == "__main__":
    # from matplotlib import pyplot as plt
    # random_regression = RandomForestRegression(input_size=3, output_size=1,
    #                        n_estimators=100,
    #                        use_bootstrap=True,
    #                        model_path="/projects/dbs/models/learning/process_models/40'HC.pth")
    # # print(random_regression.get_predicted_value(np.array([1.0])))
    # # print(random_regression.get_predicted_value(np.array([0.1])))
    #
    # import time
    #
    # import numpy as np
    #
    # start_time = time.time()
    # importances = random_regression.model.feature_importances_
    # std = np.std([tree.feature_importances_ for tree in random_regression.model.estimators_], axis=0)
    # elapsed_time = time.time() - start_time
    #
    # print(importances)
    #
    # print(f"Elapsed time to compute the importances: {elapsed_time:.3f} seconds")
    #
    # import pandas as pd
    #
    # forest_importances = pd.Series(importances, index=["A", "B", "C", "D"])
    #
    # fig, ax = plt.subplots()
    # forest_importances.plot.bar(yerr=std, ax=ax)
    # ax.set_title("Feature importances using MDI")
    # ax.set_ylabel("Mean decrease in impurity")
    # fig.tight_layout()

    import pandas as pd
    import numpy as np
    import torch
    from torch.utils.data import Dataset, Subset
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split

    class DataFrameDataset(Dataset):
        def __init__(self, dataframe, feature_cols, label_col):
            """
            Args:
                dataframe: Dein DataFrame
                feature_cols: Liste der Feature-Spalten
                label_col: Name der Label-Spalte
            """
            self.x_data = dataframe[feature_cols].values
            self.y_data = dataframe[label_col].values
            self.feature_cols = feature_cols
            self.label_col = label_col

        def __len__(self):
            return len(self.x_data)

        def __getitem__(self, idx):
            x = torch.tensor(self.x_data[idx], dtype=torch.float32)
            y = torch.tensor(self.y_data[idx], dtype=torch.float32)
            return x, y

        def get_train_and_test_set(self, split_percentage=0.8):
            """
            Teilt das Dataset in Train und Test auf

            Args:
                split_percentage: Anteil der Trainingsdaten (z.B. 0.8 = 80%)

            Returns:
                train_dataset, test_dataset
            """
            dataset_size = len(self)
            train_size = int(split_percentage * dataset_size)
            test_size = dataset_size - train_size

            # Indizes für Train/Test Split
            indices = list(range(dataset_size))
            np.random.shuffle(indices)
            train_indices = indices[:train_size]
            test_indices = indices[train_size:]

            # Erstelle Subsets
            train_dataset = Subset(self, train_indices)
            test_dataset = Subset(self, test_indices)

            return train_dataset, test_dataset

    exit()
    df = pd.read_excel()  # ToDo: Choose dataset
    dataset = DataFrameDataset(
        df,
        feature_cols=[
            "Delay",
            "Individual Attribute_18",
            "Individual Attribute_19",
            "Order Date",
        ],
        label_col="Lead Time",
    )

    # learn the model
    input_size = dataset.x_data.shape[1]
    print(f"Input Size: {input_size}")

    # Train/Test Split

    train_dataset, test_dataset = dataset.get_train_and_test_set(split_percentage=0.8)
    print(f"Train Size: {len(train_dataset)}, Test Size: {len(test_dataset)}")

    # Random Forest Modell initialisieren

    random_forest_regression = RandomForestRegression(
        input_size=input_size, n_estimators=100, max_depth=10
    )

    # Modell trainieren

    random_forest_regression.perform_training(train_dataset)

    print(random_forest_regression.get_predicted_value(np.array([10, 1211, 0, 57])))
