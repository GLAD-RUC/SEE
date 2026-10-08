"""Backward-compatible module path for paper checkpoints.

The public repository calls the decoder SEE-Net. The original table-producing
Hydra configurations used ``src.pl_modules.gemnet_cart.CSPNetVirtual``.
Keeping this alias lets released checkpoints load without editing their saved
hyperparameters.
"""

from src.pl_modules.see_net import CSPNetVirtual

__all__ = ["CSPNetVirtual"]
