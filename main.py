import argparse
import sys
import numpy as np
import pandas as pd
from airr_ml.config import AE_INPUT_DIM
from airr_ml.data import load_train_datasets, load_test_datasets, concatenate_datasets, concatenate_all
from airr_ml.encoding import compute_global_vj_maps, apply_vj_encoding, get_tcr_embeddings
from airr_ml.pipeline import train_autoencoder, build_feature_tensor_from_df_and_embeddings, save_processed_data

def main():
    parser = argparse.ArgumentParser(description="AIRR ML Pipeline")
    parser.add_argument("--mode", choices=["all", "load", "preprocess", "train_ae"], default="all", help="Pipeline step to run")
    parser.add_argument("--no-save", action="store_true", help="Do not save processed CSVs")
    args = parser.parse_args()

    # 1. Load Data
    print("Loading datasets...")
    train_datasets = load_train_datasets()
    test_datasets = load_test_datasets()

    if not train_datasets and not test_datasets:
        print("No datasets found. Exiting.")
        return

    concatenated_train_dfs = concatenate_datasets(train_datasets)
    concatenated_test_dfs = concatenate_datasets(test_datasets)

    concatenated_train_all = concatenate_all(concatenated_train_dfs)
    concatenated_test_all = concatenate_all(concatenated_test_dfs)

    if args.mode == "load":
        print("Data loaded.")
        return

    # 2. Preprocessing & Encoding
    print("Preprocessing and Encoding...")
    # Compute global maps from training data
    v_map, j_map = compute_global_vj_maps(concatenated_train_all)

    # Preprocess Train
    train_embeddings = None
    if concatenated_train_all is not None:
        concatenated_train_all = apply_vj_encoding(concatenated_train_all, v_map, j_map)

        # Calculate embeddings once
        print("Computing TCR-BERT embeddings for training data...")
        sequences = concatenated_train_all['junction_aa'].fillna('').astype(str).tolist()
        train_embeddings = get_tcr_embeddings(sequences) # (N, 768)

        # Compute norms and assign to df
        norms = np.linalg.norm(train_embeddings, axis=1).astype(float)
        concatenated_train_all['tcr_bert_encoded'] = norms

    # Preprocess Test
    if concatenated_test_all is not None:
        concatenated_test_all = apply_vj_encoding(concatenated_test_all, v_map, j_map)

        # Calculate embeddings (we might not need the full embeddings for test unless we run inference, but we need norms)
        print("Computing TCR-BERT embeddings for test data...")
        sequences = concatenated_test_all['junction_aa'].fillna('').astype(str).tolist()
        test_embeddings = get_tcr_embeddings(sequences)
        norms = np.linalg.norm(test_embeddings, axis=1).astype(float)
        concatenated_test_all['tcr_bert_encoded'] = norms

    if not args.no_save:
        if concatenated_train_all is not None:
            save_processed_data(concatenated_train_all, 'concatenated_train_all.csv')
        if concatenated_test_all is not None:
            save_processed_data(concatenated_test_all, 'concatenated_test_all.csv')

    if args.mode == "preprocess":
        print("Preprocessing done.")
        return

    # 3. Train Autoencoder
    if concatenated_train_all is not None and train_embeddings is not None:
        if args.mode == "train_ae" or args.mode == "all":
            print("Building feature tensor...")
            train_features = build_feature_tensor_from_df_and_embeddings(concatenated_train_all, train_embeddings)

            print(f"Training Autoencoder on {len(train_features)} samples...")
            train_autoencoder(train_features)

if __name__ == "__main__":
    main()
