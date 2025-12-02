import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import torch
import numpy as np
from airr_ml.models import Encoder, Decoder, Autoencoder, AttentionMIL
from airr_ml.encoding import apply_vj_encoding, compute_global_vj_maps

class TestModels(unittest.TestCase):
    def test_encoder_shape(self):
        model = Encoder(input_dim=770, latent_dim=64)
        x = torch.randn(10, 770)
        out = model(x)
        self.assertEqual(out.shape, (10, 64))

    def test_autoencoder_shape(self):
        model = Autoencoder(input_dim=770, latent_dim=64)
        x = torch.randn(10, 770)
        out = model(x)
        self.assertEqual(out.shape, (10, 770))

    def test_attention_mil_shape(self):
        # Mock encoder loading
        with patch('torch.load', return_value={}):
            with patch.object(Encoder, 'load_state_dict', return_value=None):
                 model = AttentionMIL(input_dim=770, latent_dim=64)
                 x = torch.randn(10, 770)
                 prob, weights = model(x)
                 self.assertEqual(prob.shape, (1, 1))
                 self.assertEqual(weights.shape, (10, 1))

class TestDataProcessing(unittest.TestCase):
    def test_vj_maps(self):
        df = pd.DataFrame({
            'v_call': ['V1', 'V2', 'V1', None],
            'j_call': ['J1', 'J1', 'J2', 'J1']
        })
        # The 'None' becomes '' after fillna('').
        # v_call: V1 (2), V2 (1), '' (1). Total 4.
        # V1 freq = 2/4 = 0.5.
        # J1 freq = 3/4 = 0.75.

        v_map, j_map = compute_global_vj_maps(df)
        self.assertAlmostEqual(v_map['V1'], 0.5)
        self.assertAlmostEqual(v_map['V2'], 0.25)
        self.assertAlmostEqual(j_map['J1'], 0.75)

    def test_apply_encoding(self):
        df = pd.DataFrame({
            'v_call': ['V1'],
            'j_call': ['J1']
        })
        v_map = {'V1': 0.5}
        j_map = {'J1': 0.2}
        df = apply_vj_encoding(df, v_map, j_map)
        self.assertEqual(df['v_call_encoded'].iloc[0], 0.5)
        self.assertEqual(df['j_call_encoded'].iloc[0], 0.2)

if __name__ == '__main__':
    unittest.main()
