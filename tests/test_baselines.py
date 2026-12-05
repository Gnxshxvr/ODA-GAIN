"""
Unit tests for classical and learned baselines.
"""
import unittest
import numpy as np
import pandas as pd
import torch
from src.baselines.brits import BRITS
from src.baselines.classical import (
    SeasonalClimatologyImputer,
    impute_cubic_spline,
    impute_knn,
    impute_linear_interpolation,
    impute_locf,
    impute_median,
    impute_mice,
)
from src.baselines.cwgain import CWGAINGP
from src.baselines.gru_d import GRUD
from src.baselines.grui_gan import GRUIGAN
from src.baselines.saits_csdi import CSDIDiffusion, SAITS


class TestBaselines(unittest.TestCase):

    def setUp(self):
        self.B = 2
        self.T = 48
        self.V = 7
        np.random.seed(42)
        self.values = np.random.randn(self.B, self.T, self.V).astype(np.float32)
        self.mask = np.ones((self.B, self.T, self.V), dtype=np.float32)
        self.mask[:, 10:20, 0] = 0.0  # Gap of length 10 on variable 0
        self.mask[:, 15:25, 1] = 0.0  # Simultaneous gap on variable 1
        self.train_medians = {
            v: 0.0 for v in ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]
        }
        self.timestamps = pd.date_range("2020-01-01", periods=self.T, freq="30min").values
        self.timestamps_batch = np.tile(self.timestamps, (self.B, 1))

    def test_classical_baselines(self):
        # Median
        res_med = impute_median(self.values, self.mask, self.train_medians)
        self.assertEqual(res_med.shape, self.values.shape)
        self.assertFalse(np.isnan(res_med).any())

        # LOCF
        res_locf = impute_locf(self.values, self.mask, self.train_medians)
        self.assertEqual(res_locf.shape, self.values.shape)
        self.assertFalse(np.isnan(res_locf).any())

        # Linear
        res_lin = impute_linear_interpolation(self.values, self.mask, self.train_medians)
        self.assertEqual(res_lin.shape, self.values.shape)
        self.assertFalse(np.isnan(res_lin).any())

        # Spline
        res_spl = impute_cubic_spline(self.values, self.mask, self.train_medians)
        self.assertEqual(res_spl.shape, self.values.shape)
        self.assertFalse(np.isnan(res_spl).any())

        # Climatology
        clim = SeasonalClimatologyImputer()
        dates = pd.date_range("2020-01-01", periods=200, freq="30min")
        df_dummy = pd.DataFrame(
            np.random.randn(200, self.V),
            columns=["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"],
        )
        df_dummy["TIMESTAMP_START"] = dates
        clim.fit(df_dummy)
        res_clim = clim.impute(self.values, self.mask, self.timestamps_batch)
        self.assertEqual(res_clim.shape, self.values.shape)
        self.assertFalse(np.isnan(res_clim).any())

        # kNN
        res_knn = impute_knn(self.values, self.mask, n_neighbors=3, train_medians=self.train_medians)
        self.assertEqual(res_knn.shape, self.values.shape)
        self.assertFalse(np.isnan(res_knn).any())

        # MICE
        res_mice = impute_mice(self.values, self.mask, max_iter=5, train_medians=self.train_medians)
        self.assertEqual(res_mice.shape, self.values.shape)
        self.assertFalse(np.isnan(res_mice).any())

    def test_learned_baselines(self):
        t_val = torch.tensor(self.values)
        t_mask = torch.tensor(self.mask)
        t_delta = torch.ones(self.B, self.T, self.V)

        # GRU-D
        grud = GRUD(input_dim=7, hidden_dim=32)
        _, out_grud = grud(t_val, t_mask, t_delta)
        self.assertEqual(out_grud.shape, (self.B, self.T, self.V))

        # BRITS
        brits = BRITS(input_dim=7, hidden_dim=32)
        out_brits = brits(t_val, t_mask, t_delta)
        self.assertEqual(out_brits.shape, (self.B, self.T, self.V))

        # CWGAIN-GP
        cwgain = CWGAINGP(input_dim=7, hidden_dim=32)
        _, out_cwgain = cwgain(t_val * t_mask, t_mask)
        self.assertEqual(out_cwgain.shape, (self.B, self.T, self.V))

        # GRUI-GAN
        grui = GRUIGAN(input_dim=7, hidden_dim=32)
        _, out_grui = grui(t_val * t_mask, t_mask, t_delta)
        self.assertEqual(out_grui.shape, (self.B, self.T, self.V))

        # SAITS
        saits = SAITS(input_dim=7, d_model=32, n_heads=2, n_layers=1)
        _, out_saits = saits(t_val * t_mask, t_mask)
        self.assertEqual(out_saits.shape, (self.B, self.T, self.V))

        # CSDI (smoke test with 2 samples)
        csdi = CSDIDiffusion(input_dim=7, hidden_dim=32, n_steps=5)
        out_csdi = csdi.sample_point_prediction(t_val * t_mask, t_mask, n_samples=2)
        self.assertEqual(out_csdi.shape, (self.B, self.T, self.V))


if __name__ == "__main__":
    unittest.main()
