import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from typing import List, Tuple, Dict, Optional
from .config import MODEL_PATH, DEVICE, EMBED_BATCH_SIZE

# Initialize Tokenizer and Model lazily to avoid overhead on import if not needed
_tokenizer = None
_model = None

def get_model_and_tokenizer():
    global _tokenizer, _model
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if _model is None:
        _model = AutoModel.from_pretrained(MODEL_PATH)
        _model.to(DEVICE)
        _model.eval()
    return _tokenizer, _model

def compute_global_vj_maps(df: pd.DataFrame) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute global v/j relative frequency maps from a DataFrame.
    """
    if df is None or df.empty:
        return {}, {}

    # Use fillna('') to avoid NaNs as keys
    v_counts = df['v_call'].fillna('').value_counts()
    j_counts = df['j_call'].fillna('').value_counts()

    v_total = v_counts.sum() if not v_counts.empty else 1
    j_total = j_counts.sum() if not j_counts.empty else 1

    v_map = (v_counts / float(v_total)).to_dict()
    j_map = (j_counts / float(j_total)).to_dict()

    return v_map, j_map

def apply_vj_encoding(df: pd.DataFrame, v_map: Dict[str, float], j_map: Dict[str, float]) -> pd.DataFrame:
    """
    Applies V/J encoding to the DataFrame in place.
    """
    if df is None:
        return None

    df['v_call'] = df['v_call'].fillna('').astype(str)
    df['j_call'] = df['j_call'].fillna('').astype(str)

    df['v_call_encoded'] = df['v_call'].map(lambda x: float(v_map.get(x, 0.0))).astype(float)
    df['j_call_encoded'] = df['j_call'].map(lambda x: float(j_map.get(x, 0.0))).astype(float)
    return df

def get_tcr_embeddings(sequence_list: List[str], batch_size: int = 2048) -> np.ndarray:
    """
    Generates BERT embeddings for a list of sequences.
    """
    tokenizer, model = get_model_and_tokenizer()

    if not sequence_list:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)

    all_embeddings = []

    # We can use tqdm here
    iterator = range(0, len(sequence_list), batch_size)
    for start in tqdm(iterator, desc="Embedding batches", leave=False):
        end = start + batch_size
        batch_seqs = sequence_list[start:end]

        inputs = tokenizer(batch_seqs, padding='longest', truncation=True,
                           max_length=64, return_tensors='pt')

        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            if DEVICE.type == 'cuda':
                with torch.cuda.amp.autocast():
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)

        embeddings = outputs.last_hidden_state.mean(dim=1)
        all_embeddings.append(embeddings.cpu().numpy().astype(np.float32))

    if all_embeddings:
        return np.vstack(all_embeddings)
    else:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)

def compute_tcrbert_encoded_on_df(df: pd.DataFrame, batch_size: int = EMBED_BATCH_SIZE, chunk_size: int = 8192) -> pd.DataFrame:
    """
    Compute per-row scalar TCR-BERT encoding (norm) using get_tcr_embeddings in chunks.
    Modifies DataFrame in-place.
    """
    if 'junction_aa' not in df.columns:
        df['junction_aa'] = ''

    n = len(df)
    if n == 0:
        df['tcr_bert_encoded'] = 0.0
        return df

    df['tcr_bert_encoded'] = 0.0

    # Convert to list once to avoid repeated indexing overhead
    all_seqs = df['junction_aa'].fillna('').astype(str).tolist()

    for start in tqdm(range(0, n, chunk_size), desc="TCR-BERT chunks", leave=True):
        end = min(start + chunk_size, n)
        seqs = all_seqs[start:end]
        if not seqs:
            continue
        emb_np = get_tcr_embeddings(seqs, batch_size=batch_size)
        norms = np.linalg.norm(emb_np, axis=1).astype(float)
        df.loc[df.index[start:end], 'tcr_bert_encoded'] = norms

    return df
