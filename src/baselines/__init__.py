"""Baselines module for ODA-GAIN benchmark."""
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

from src.baselines.mds import impute_mds

from src.baselines.training import (
    train_brits,
    train_csdi,
    train_cwgain,
    train_grud,
    train_gruigan,
    train_saits,
)

__all__ = [
    "impute_median",
    "impute_locf",
    "impute_linear_interpolation",
    "impute_cubic_spline",
    "SeasonalClimatologyImputer",
    "impute_knn",
    "impute_mice",
    "impute_mds",
    "GRUD",
    "BRITS",
    "CWGAINGP",
    "GRUIGAN",
    "SAITS",
    "CSDIDiffusion",
    "train_grud",
    "train_brits",
    "train_cwgain",
    "train_gruigan",
    "train_saits",
    "train_csdi",
]
