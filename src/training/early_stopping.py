"""
Early stopping tracker per Section 10 & 12.
Monitors validation NRMSE with patience = 10 epochs.
Restores best generator checkpoint.
"""
from typing import Optional
import copy
import torch


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = float("inf")
        self.best_epoch = 0
        self.best_state_dict: Optional[dict] = None
        self.counter = 0
        self.should_stop = False

    def update(self, val_nrmse: float, epoch: int, model: torch.nn.Module) -> bool:
        """
        Returns True if a new best checkpoint was found, False otherwise.
        """
        if val_nrmse < self.best_score - self.min_delta:
            self.best_score = val_nrmse
            self.best_epoch = epoch
            if hasattr(model, "generator"):
                self.best_state_dict = copy.deepcopy(model.generator.state_dict())
            else:
                self.best_state_dict = copy.deepcopy(model.state_dict())
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False

    def restore_best_weights(self, model: torch.nn.Module):
        if self.best_state_dict is not None:
            if hasattr(model, "generator"):
                model.generator.load_state_dict(self.best_state_dict)
            else:
                model.load_state_dict(self.best_state_dict)
