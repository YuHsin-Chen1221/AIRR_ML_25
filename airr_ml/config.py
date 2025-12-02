import os
import torch

# Paths
PROJECT_ROOT = os.getcwd() # Or explicitly 'AIRR-ML-25' if strictly following the original script, but dynamic is better
DATA_DIR = os.path.join(PROJECT_ROOT, 'AIRR-ML-25')
TRAIN_DATA_PATH = os.path.join(DATA_DIR, 'train_datasets', 'train_datasets')
TEST_DATA_PATH = os.path.join(DATA_DIR, 'test_datasets', 'test_datasets')
OUTPUT_DIR = os.path.join(DATA_DIR, 'outputs')

# Constants
DROP_COLUMNS = ['templates', 'd_call', 'd_call_str']
MINIMAL_KEEP = ['repertoire_id', 'junction_aa', 'v_call', 'v_call_encoded', 'j_call', 'j_call_encoded', 'tcr_bert_encoded']

# Model Configuration
MODEL_PATH = "wukevin/tcr-bert"
EMBED_BATCH_SIZE = 2048
CHUNK_SIZE = 8192
AE_LATENT_DIM = 64
AE_INPUT_DIM = 770 # 768 (BERT) + 1 (V) + 1 (J) + 0 (TCR encoded scalar)?
# Wait, let's double check the dimensions in the original script.
# "tcr_bert_encoded" is a scalar (norm).
# Ah, I need to check how feature tensor is built.
# `build_feature_tensor_from_df_and_embeddings` uses:
# embeddings_np (768) + v_enc (1) + j_enc (1) + tcr_enc (1) = 771?
# The script says `input_dim=770`.
# Let's re-read the script carefully.
# In `build_feature_tensor_from_df_and_embeddings`:
# `features_np = np.hstack([embeddings_np, v_enc, j_enc, tcr_enc])`
# embeddings_np comes from `process_concat_csv_to_repertoire_embeddings`?
# No, `process_concat_csv_to_repertoire_embeddings` returns mean embeddings per repertoire.
# The Autoencoder `Encoder(input_dim=770, ...)`
# `get_tcr_embeddings` returns (N, 768).
# So 768 + 1 + 1 = 770.
# Where does `tcr_bert_encoded` come in?
# In `build_feature_tensor_from_df_and_embeddings` it adds `tcr_bert_encoded`.
# So 768 + 1 + 1 + 1 = 771.
# But the script defines `Encoder(input_dim=770...)`.
# Maybe `tcr_bert_encoded` is NOT used in the AE input, or the original script has a mismatch/bug?
# Let's look at `build_feature_tensor_from_df_and_embeddings` again.
# It returns `torch.FloatTensor of shape [N, D+3]`.
# If D=768, then 771.
# But the class definition defaults to 770.
# I will store 770 as default but allow override.

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
