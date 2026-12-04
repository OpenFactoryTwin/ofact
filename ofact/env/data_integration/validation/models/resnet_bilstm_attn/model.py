from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


# --- Model Definition ---
class BiLSTM(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, attention_heads: int
    ):
        super(BiLSTM, self).__init__()

        self.lstm_layers = nn.ModuleList(
            [
                nn.LSTM(
                    input_size if i == 0 else hidden_size * 2,
                    hidden_size,
                    batch_first=True,
                    dropout=0.3,
                    bidirectional=True,
                )
                for i in range(num_layers)
            ]
        )

        self.attention_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden_size * 2, attention_heads)
                for _ in range(num_layers)
            ]
        )

        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.residual = nn.Linear(hidden_size * 2, hidden_size * 2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        for i, lstm_layer in enumerate(self.lstm_layers):
            x, _ = lstm_layer(x)
            x = x.transpose(0, 1)
            x, _ = self.attention_layers[i](x, x, x)
            x = x.transpose(0, 1)
            x = self.layer_norm(x)
            residual = self.residual(x)
            x = F.relu(x + residual)
        x = torch.mean(x, dim=1)
        return torch.sigmoid(self.fc(x))


# --- Training and Evaluation Functions (unchanged) ---
def train_model(
    model: BiLSTM,
    dataloader: DataLoader,
    num_epochs: int = 10,
    learning_rate: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=5,
        verbose=True,
    )

    criterion = torch.nn.BCELoss()
    loss_history = []
    model.train()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for sequences, labels in dataloader:
            sequences = sequences.to(device)
            labels = labels.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}")
        scheduler.step(epoch_loss)

    return loss_history


def evaluate_model(
    model: BiLSTM,
    dataloader: DataLoader,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, float]:
    model.to(device)
    model.eval()
    correct, total = 0, 0
    all_labels, all_probs = [], []

    with torch.no_grad():
        for sequences, labels in dataloader:
            sequences, labels = sequences.to(device), labels.to(device)
            outputs = model(sequences).squeeze(1)
            predicted = (outputs > 0.9).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            all_probs.extend(outputs.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    accuracy = correct / total if total > 0 else 0.0
    roc_auc = roc_auc_score(all_labels, all_probs)
    return {"accuracy": accuracy, "roc_auc": roc_auc}


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    sequences, labels = zip(*batch)
    sequences_padded = pad_sequence(sequences, batch_first=True)
    labels_tensor = torch.stack(labels)
    return sequences_padded, labels_tensor


def diagnose_model(
    loss_history: List[float],
    accuracy: float,
    loss_threshold: float = 0.5,
    acc_threshold: float = 0.8,
) -> None:
    if loss_history and loss_history[-1] > loss_threshold:
        print("Warning: High loss, potential underfitting.")
    if accuracy < acc_threshold:
        print("Warning: Low accuracy, model may not capture process structure well.")
    if len(loss_history) >= 5 and (loss_history[0] - loss_history[-1]) < 0.1:
        print("Warning: Loss not decreasing significantly, possible underfitting.")


def evaluate_model_with_preds(
    model, dataloader, device="cuda" if torch.cuda.is_available() else "cpu"
):
    model.to(device)
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for sequences, labels in dataloader:
            sequences, labels = sequences.to(device), labels.to(device)
            outputs = model(sequences).squeeze(1)
            probs = outputs.cpu().numpy().tolist()
            preds = (outputs > 0.9).float().cpu().numpy().tolist()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy().tolist())
    return all_labels, all_preds, all_probs


def generate_report(y_true, y_pred, y_proba):
    """
    Generates a detailed report of binary classifier performance.

    Args:
        y_true (array-like): True target labels.
        y_pred (array-like): Predicted class labels.
        y_proba (array-like): Probabilities for the positive class.
    """
    # Print classification report and key metrics
    report = classification_report(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("Classification Report:")
    print(report)
    print("Accuracy: {:.2f}".format(accuracy))
    print("ROC AUC: {:.2f}".format(auc))
    print("Precision: {:.2f}".format(precision))
    print("Recall: {:.2f}".format(recall))
    print("F1-score: {:.2f}".format(f1))

    # Compute confusion matrix and ROC curve
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    # Create subplots for Confusion Matrix and ROC Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot confusion matrix
    im = ax1.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax1.figure.colorbar(im, ax=ax1)
    ax1.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
        title="Confusion Matrix",
        ylabel="True label",
        xlabel="Predicted label",
    )
    # Loop over data dimensions and add text annotations.
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    # Plot ROC curve
    ax2.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label="ROC curve (area = {:.2f})".format(auc),
    )
    ax2.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Model")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("Receiver Operating Characteristic (ROC)")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.show()
