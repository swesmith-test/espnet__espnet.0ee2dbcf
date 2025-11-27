import logging
from typing import Optional

import torch
import torch.nn.functional as F
from typeguard import typechecked


class CTC(torch.nn.Module):
    """CTC module.

    Args:
        odim: dimension of outputs
        encoder_output_size: number of encoder projection units
        dropout_rate: dropout rate (0.0 ~ 1.0)
        ctc_type: builtin or gtnctc
        reduce: reduce the CTC loss into a scalar
        ignore_nan_grad: Same as zero_infinity (keeping for backward compatiblity)
        zero_infinity:  Whether to zero infinite losses and the associated gradients.
    """

    @typechecked
    def __init__(self, odim: int, encoder_output_size: int, dropout_rate:
        float=0.0, ctc_type: str='builtin', reduce: bool=True,
        ignore_nan_grad: Optional[bool]=None, zero_infinity: bool=True,
        brctc_risk_strategy: str='exp', brctc_group_strategy: str='end',
        brctc_risk_factor: float=0.0):
        """TODO: Implement this function"""
        pass

    def loss_fn(self, th_pred, th_target, th_ilen, th_olen) ->torch.Tensor:
        """TODO: Implement this function"""
        pass

    def forward(self, hs_pad, hlens, ys_pad, ys_lens):
        """Calculate CTC loss.

        Args:
            hs_pad: batch of padded hidden state sequences (B, Tmax, D)
            hlens: batch of lengths of hidden state sequences (B)
            ys_pad: batch of padded character id sequence tensor (B, Lmax)
            ys_lens: batch of lengths of character sequence (B)
        """
        """TODO: Implement this function"""
        pass

    def softmax(self, hs_pad):
        """softmax of frame activations

        Args:
            Tensor hs_pad: 3d tensor (B, Tmax, eprojs)
        Returns:
            torch.Tensor: softmax applied 3d tensor (B, Tmax, odim)
        """
        """TODO: Implement this function"""
        pass

    def log_softmax(self, hs_pad):
        """log_softmax of frame activations

        Args:
            Tensor hs_pad: 3d tensor (B, Tmax, eprojs)
        Returns:
            torch.Tensor: log softmax applied 3d tensor (B, Tmax, odim)
        """
        """TODO: Implement this function"""
        pass

    def argmax(self, hs_pad):
        """argmax of frame activations

        Args:
            torch.Tensor hs_pad: 3d tensor (B, Tmax, eprojs)
        Returns:
            torch.Tensor: argmax applied 2d tensor (B, Tmax)
        """
        """TODO: Implement this function"""
        pass

    def forced_align(self, hs_pad, hlens, ys_pad, ys_lens, blank_idx=0):
        """Force alignment between input and target sequences (Viterbi path).

        Args:
            hs_pad: batch of padded hidden state sequences (B, Tmax, D)
            hlens: batch of lengths of hidden state sequences (B)
            ys_pad: batch of padded character id sequence tensor (B, Lmax)
            ys_lens: batch of lengths of character sequence (B)
            blank_idx: index of blank symbol
            Note: B must be 1.

        Returns:
            alignments: Tuple(tensor, tensor):
                - Label for each time step in the alignment path computed
                using forced alignment.
                - Log probability scores of the labels for each time step.

        """
        """TODO: Implement this function"""
        pass
