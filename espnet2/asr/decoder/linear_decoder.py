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
        super().__init__()
        import torch.nn as nn

        self.vocab_size = int(vocab_size)
        self.encoder_output_size = int(encoder_output_size)
        self.pooling = pooling
        self.dropout = float(dropout)

        # simple dropout and linear classifier
        self.dropout_layer = nn.Dropout(self.dropout)
        self.output_layer = nn.Linear(self.encoder_output_size, self.vocab_size)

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
        import torch.nn.functional as F

        # hs_pad: (B, Tmax, D)
        batch_size, maxlen, dim = hs_pad.size()
        if hlens is None:
            # treat as all full length
            hlens = hs_pad.new_full((batch_size,), maxlen, dtype=torch.long)

        pooling = self.pooling.lower() if isinstance(self.pooling, str) else self.pooling

        if pooling == 'mean':
            # create pad mask: True for padding positions
            mask = make_pad_mask(hlens, hs_pad)  # shape (B, Tmax)
            valid = ~mask  # True where valid
            valid = valid.unsqueeze(-1)  # (B, Tmax, 1)
            valid_f = valid.type_as(hs_pad)
            summed = (hs_pad * valid_f).sum(dim=1)  # (B, D)
            lengths = hlens.to(hs_pad.dtype).clamp(min=1).unsqueeze(1)  # (B,1)
            pooled = summed / lengths
        elif pooling == 'max':
            # mask padded positions to -inf so they don't affect max
            mask = make_pad_mask(hlens, hs_pad)  # True for padding
            mask = mask.unsqueeze(-1)  # (B, Tmax, 1)
            neg_inf = torch.finfo(hs_pad.dtype).min
            hs_masked = hs_pad.masked_fill(mask, neg_inf)
            pooled, _ = hs_masked.max(dim=1)  # (B, D)
        elif pooling == 'last':
            # pick last valid frame per sample
            # hlens are lengths; index = hlens - 1
            idx = (hlens - 1).clamp(min=0)  # (B,)
            idx = idx.to(torch.long)
            # gather for each batch
            # prepare indices for gather: (B,1,D) to gather along dim=1
            idx2 = idx.view(-1, 1, 1).expand(-1, 1, hs_pad.size(2))
            pooled = hs_pad.gather(1, idx2).squeeze(1)  # (B, D)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling}")

        dropped = self.dropout_layer(pooled)
        logits = self.output_layer(dropped)  # (B, vocab_size)
        logp = F.log_softmax(logits, dim=-1)
        # return log-probs and None for state
        return logp, None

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
        import torch.nn.functional as F

        if x.dim() == 1:
            # single frame (D,) -> treat as length 1
            x = x.unsqueeze(0)
        # x shape (T, D)
        pooling = self.pooling.lower() if isinstance(self.pooling, str) else self.pooling
        if pooling == 'mean':
            pooled = x.mean(dim=0, keepdim=False)  # (D,)
        elif pooling == 'max':
            pooled, _ = x.max(dim=0)
        elif pooling == 'last':
            pooled = x[-1]
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling}")

        dropped = self.dropout_layer(pooled)
        logits = self.output_layer(dropped)  # (vocab_size,)
        logp = F.log_softmax(logits, dim=-1)
        return logp, None

    def output_size(self) ->int:
        """Get the output size."""
        """TODO: Implement this function"""
        return self.vocab_size
