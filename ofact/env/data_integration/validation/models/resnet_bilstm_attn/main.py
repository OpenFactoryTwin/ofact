import logging

import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader

from ofact.env.data_integration.validation.models.resnet_bilstm_attn.dataset import (
    BiLSTMDataset,
)
from ofact.env.data_integration.validation.models.resnet_bilstm_attn.model import (
    BiLSTM,
    train_model,
    evaluate_model,
    diagnose_model,
    evaluate_model_with_preds,
    generate_report,
    collate_fn,
)


def run_bilstm_pipeline(final_data):
    # Create features X and target y (adjust feature columns as required)
    X = final_data.drop(columns=["is_valid", "start_time", "end_time"], errors="ignore")
    y = final_data["is_valid"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    df_train_mod = pd.concat([X_train, y_train], axis=1)
    df_test_mod = pd.concat([X_test, y_test], axis=1)

    train_dataset = BiLSTMDataset(df_train_mod, sequence_length=19)
    test_dataset = BiLSTMDataset(df_test_mod, sequence_length=19)

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn
    )
    test_loader = DataLoader(test_dataset, batch_size=32, collate_fn=collate_fn)

    logging.info("CUDA IS AVAILABLE? %s", torch.cuda.is_available())
    logging.info("Train dataset size: %d", len(train_dataset))
    logging.info("df_train_mod shape: %s", df_train_mod.shape)

    model = BiLSTM(input_size=12, hidden_size=512, num_layers=1, attention_heads=4)
    loss_history = train_model(model, train_loader, num_epochs=10)
    metrics = evaluate_model(model, test_loader)
    logging.info("Test Accuracy: %s", metrics["accuracy"])
    logging.info("Test ROC AUC: %s", metrics["roc_auc"])

    diagnose_model(loss_history, metrics["accuracy"])
    all_labels, all_preds, all_probs = evaluate_model_with_preds(model, test_loader)
    generate_report(all_labels, all_preds, all_probs)

    torch.save(model.state_dict(), "BiLSTM_model.pth")
