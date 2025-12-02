import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Optional, List
from torch.utils.data import DataLoader, TensorDataset

from .config import DEVICE, OUTPUT_DIR, AE_LATENT_DIM, AE_INPUT_DIM
from .models import Autoencoder
from .encoding import get_tcr_embeddings

def train_autoencoder(
    train_features: torch.Tensor,
    epochs: int = 2,
    batch_size: int = 1024,
    save_path: str = "encoder_weights.pth"
):
    """
    Trains the Autoencoder and saves the encoder weights.
    """
    model = Autoencoder(input_dim=train_features.shape[1], latent_dim=AE_LATENT_DIM).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    dataset = TensorDataset(train_features)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            x = batch[0].to(DEVICE)
            optimizer.zero_grad()
            reconstructed = model(x)
            loss = criterion(reconstructed, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"AE Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    torch.save(model.encoder.state_dict(), save_path)
    print(f"Saved encoder weights to {save_path}")
    return model

def build_feature_tensor_from_df_and_embeddings(df: pd.DataFrame, embeddings_np: np.ndarray) -> torch.FloatTensor:
    """
    Build feature tensor given 2D embeddings numpy array and df containing
    v_call_encoded, j_call_encoded, tcr_bert_encoded columns.
    """
    v_enc = df['v_call_encoded'].fillna(0.0).to_numpy().reshape(-1,1)
    j_enc = df['j_call_encoded'].fillna(0.0).to_numpy().reshape(-1,1)
    tcr_enc = df['tcr_bert_encoded'].fillna(0.0).to_numpy().reshape(-1,1)

    # Ensure dimensions match
    if embeddings_np.shape[0] != v_enc.shape[0]:
        raise ValueError(f"Shape mismatch: embeddings {embeddings_np.shape[0]}, df {v_enc.shape[0]}")

    features_np = np.hstack([embeddings_np, v_enc, j_enc, tcr_enc]).astype(np.float32)
    return torch.from_numpy(features_np)

def save_processed_data(df: pd.DataFrame, filename: str, output_dir: str = OUTPUT_DIR):
    """
    Saves the DataFrame to a CSV file in the output directory.
    """
    from .config import MINIMAL_KEEP, DROP_COLUMNS

    if df is None:
        return

    os.makedirs(output_dir, exist_ok=True)

    # Drop temp columns
    df_to_save = df.drop(columns=DROP_COLUMNS, errors='ignore')

    # Keep only minimal columns if they exist
    cols = [c for c in MINIMAL_KEEP if c in df_to_save.columns]
    if cols:
        df_to_save = df_to_save[cols]

    output_path = os.path.join(output_dir, filename)
    df_to_save.to_csv(output_path, index=False)
    print(f'Saved {output_path}')
