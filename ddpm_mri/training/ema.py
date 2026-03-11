"""
Exponential Moving Average (EMA) for model weights.
"""

import torch
import torch.nn as nn
from typing import Optional
from copy import deepcopy


class EMA:
    """
    Exponential Moving Average for model parameters.

    Maintains a shadow copy of model weights that is updated as:
        shadow = decay * shadow + (1 - decay) * current

    EMA weights typically produce better samples than the training weights.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        update_every: int = 10,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            model: Model to track
            decay: EMA decay rate (higher = slower update)
            update_every: Update EMA every N steps
            device: Device for shadow model
        """
        self.model = model
        self.decay = decay
        self.update_every = update_every
        self.step_counter = 0

        # Create shadow model
        self.shadow = deepcopy(model)
        self.shadow.requires_grad_(False)

        if device is not None:
            self.shadow.to(device)

        # Copy initial weights
        self._copy_params()

    def _copy_params(self):
        """Copy parameters from model to shadow."""
        with torch.no_grad():
            for shadow_param, model_param in zip(
                self.shadow.parameters(), self.model.parameters()
            ):
                shadow_param.copy_(model_param)

    @torch.no_grad()
    def update(self):
        """Update shadow parameters with EMA."""
        self.step_counter += 1

        if self.step_counter % self.update_every != 0:
            return

        for shadow_param, model_param in zip(
            self.shadow.parameters(), self.model.parameters()
        ):
            shadow_param.lerp_(model_param, 1 - self.decay)

    def apply_shadow(self):
        """Apply shadow weights to model (for evaluation)."""
        self._swap_parameters()

    def restore(self):
        """Restore original model weights (after evaluation)."""
        self._swap_parameters()

    def _swap_parameters(self):
        """Swap model and shadow parameters."""
        with torch.no_grad():
            for shadow_param, model_param in zip(
                self.shadow.parameters(), self.model.parameters()
            ):
                temp = model_param.clone()
                model_param.copy_(shadow_param)
                shadow_param.copy_(temp)

    def state_dict(self):
        """Get state dict for checkpointing."""
        return {
            "shadow": self.shadow.state_dict(),
            "step_counter": self.step_counter,
        }

    def load_state_dict(self, state_dict):
        """Load state dict from checkpoint."""
        self.shadow.load_state_dict(state_dict["shadow"])
        self.step_counter = state_dict["step_counter"]

    def to(self, device: torch.device):
        """Move shadow model to device."""
        self.shadow.to(device)
        return self
