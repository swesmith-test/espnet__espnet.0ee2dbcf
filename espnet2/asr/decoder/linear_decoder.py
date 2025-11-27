"""A simple linear layer decoder.

This can be used for classification tasks from sequence input.
"""

import logging
from typing import Tuple

import torch
from typeguard import typechecked

from espnet2.asr.decoder.abs_decoder import AbsDecoder
from espnet.nets.pytorch_backend.nets_utils import make_pad_mask


class LinearDecoder(AbsDecoder):

    @typechecked
    def __init__(self, vocab_size: int, encoder_output_size: int, pooling:
        str='mean', dropout: float=0.0):
        """Initialize the module."""
        """TODO: Implement this function"""
        pass

    def forward(self, hs_pad: torch.Tensor, hlens: torch.Tensor, ys_in_pad:
        torch.Tensor=None, ys_in_lens: torch.Tensor=None) ->Tuple[torch.
        Tensor, torch.Tensor]:
        """Forward method.

        Args:
            hs_pad: (B, Tmax, D)
            hlens: (B,)
        Returns:
            output: (B, n_classes)
        """
        """TODO: Implement this function"""
        pass

    def score(self, ys, state, x):
        """Classify x.

        Args:
            ys: Not used
            state: Not used
            x: (T, D). this should be a single sample without
                any padding ie batch size=1.
        Returns:
            logp: log probabilities over (n_classes,)
            state: None
        Assumes that x is a single unpadded sequence.
        """
        """TODO: Implement this function"""
        pass

    def output_size(self) ->int:
        """Get the output size."""
        """TODO: Implement this function"""
        pass
