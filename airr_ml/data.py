import os
import pandas as pd
from typing import Dict, List, Optional
from .config import DROP_COLUMNS, TRAIN_DATA_PATH, TEST_DATA_PATH

def load_datasets(base_path: str, dataset_prefix: str, num_datasets: int = 10) -> Dict[str, List[pd.DataFrame]]:
    """
    Loads datasets from the given base path.

    Args:
        base_path: Path to the directory containing dataset folders.
        dataset_prefix: Prefix of the dataset folders (e.g., 'train_dataset_').
        num_datasets: Number of datasets to load.

    Returns:
        A dictionary mapping dataset names to lists of DataFrames.
    """
    datasets = {}

    if not os.path.exists(base_path):
        print(f"Warning: Base path {base_path} does not exist. Skipping load.")
        return datasets

    for i in range(1, num_datasets + 1):
        dataset_name = f'{dataset_prefix}{i}'
        dataset_path = os.path.join(base_path, dataset_name)

        if os.path.isdir(dataset_path):
            datasets[dataset_name] = []
            for file_name in sorted(os.listdir(dataset_path)):
                if file_name.endswith('.tsv'):
                    file_path = os.path.join(dataset_path, file_name)
                    try:
                        df = pd.read_csv(file_path, sep='\t')
                        df['repertoire_id'] = os.path.splitext(file_name)[0]

                        # Ensure v_call/j_call exist
                        for c in ('v_call', 'j_call'):
                            if c not in df.columns:
                                df[c] = pd.NA

                        # Drop unwanted columns
                        df = df.drop(columns=DROP_COLUMNS, errors='ignore')
                        datasets[dataset_name].append(df)
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")

    return datasets

def load_train_datasets() -> Dict[str, List[pd.DataFrame]]:
    return load_datasets(TRAIN_DATA_PATH, 'train_dataset_')

def load_test_datasets() -> Dict[str, List[pd.DataFrame]]:
    return load_datasets(TEST_DATA_PATH, 'test_dataset_')

def concatenate_datasets(datasets: Dict[str, List[pd.DataFrame]]) -> Dict[str, pd.DataFrame]:
    """
    Concatenates lists of DataFrames into single DataFrames per dataset.
    """
    concatenated = {}
    for dataset_name, dfs in datasets.items():
        if dfs:
            concat_df = pd.concat(dfs, ignore_index=True)
            concatenated[dataset_name] = concat_df.drop(columns=DROP_COLUMNS, errors='ignore')
    return concatenated

def concatenate_all(concatenated_dfs: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Concatenates all dataset DataFrames into one giant DataFrame.
    """
    if concatenated_dfs:
        all_df = pd.concat(list(concatenated_dfs.values()), ignore_index=True)
        return all_df.drop(columns=DROP_COLUMNS, errors='ignore')
    return None
