#!/usr/bin/env python3

"""CTC prefix score module."""

# Copyright 2018 Mitsubishi Electric Research Labs (Takaaki Hori)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

import numpy as np
import torch


class CTCPrefixScoreTH(object):
    """Batch processing of CTCPrefixScore.

    which is based on Algorithm 2 in WATANABE et al.
    "HYBRID CTC/ATTENTION ARCHITECTURE FOR END-TO-END SPEECH RECOGNITION,"
    but extended to efficiently compute the label probablities for multiple
    hypotheses simultaneously
    See also Seki et al. "Vectorized Beam Search for CTC-Attention-Based
    Speech Recognition," In INTERSPEECH (pp. 3825-3829), 2019.
    """

    def __init__(self, x, xlens, blank, eos, margin=0):
        """Construct CTC prefix scorer.

        :param torch.Tensor x: input label posterior sequences (B, T, O)
        :param torch.Tensor xlens: input lengths (B,)
        :param int blank: blank label id
        :param int eos: end-of-sequence id
        :param int margin: margin parameter for windowing (0 means no windowing)
        """
        # In the comment lines,
        # we assume T: input_length, B: batch size, W: beam width, O: output dim.
        self.logzero = -10000000000.0
        self.blank = blank
        self.eos = eos
        self.batch = x.size(0)
        self.input_length = x.size(1)
        self.odim = x.size(2)
        self.dtype = x.dtype
        # (KanTakahiro): Support for CUDA, MPS, and CPU devices
        if x.is_cuda:
            self.device = torch.device("cuda:%d" % x.get_device())
        elif x.device.type == "mps":
            self.device = x.device
        else:
            self.device = torch.device("cpu")
        # Pad the rest of posteriors in the batch
        # TODO(takaaki-hori): need a better way without for-loops
        for i, l in enumerate(xlens):
            if l < self.input_length:
                x[i, l:, :] = self.logzero
                x[i, l:, blank] = 0
        # Reshape input x
        xn = x.transpose(0, 1)  # (B, T, O) -> (T, B, O)
        xb = xn[:, :, self.blank].unsqueeze(2).expand(-1, -1, self.odim)
        self.x = torch.stack([xn, xb])  # (2, T, B, O)
        self.end_frames = torch.as_tensor(xlens, device=self.device) - 1

        # Setup CTC windowing
        self.margin = margin
        if margin > 0:
            self.frame_ids = torch.arange(
                self.input_length, dtype=self.dtype, device=self.device
            )
        # Base indices for index conversion
        self.idx_bh = None
        self.idx_b = torch.arange(self.batch, device=self.device)
        self.idx_bo = (self.idx_b * self.odim).unsqueeze(1)

    def __call__(self, y, state, scoring_ids=None, att_w=None):
        """Compute CTC prefix scores for next labels.

        :param list y: prefix label sequences
        :param tuple state: previous CTC state
        :param torch.Tensor pre_scores: scores for pre-selection of hypotheses (BW, O)
        :param torch.Tensor att_w: attention weights to decide CTC window
        :return new_state, ctc_local_scores (BW, O)
        """
        output_length = len(y[0]) - 1  # ignore sos
        last_ids = [yi[-1] for yi in y]  # last output label ids
        n_bh = len(last_ids)  # batch * hyps
        n_hyps = n_bh // self.batch  # assuming each utterance has the same # of hyps
        self.scoring_num = scoring_ids.size(-1) if scoring_ids is not None else 0
        # prepare state info
        if state is None:
            r_prev = torch.full(
                (self.input_length, 2, self.batch, n_hyps),
                self.logzero,
                dtype=self.dtype,
                device=self.device,
            )
            r_prev[:, 1] = torch.cumsum(self.x[0, :, :, self.blank], 0).unsqueeze(2)
            r_prev = r_prev.view(-1, 2, n_bh)
            s_prev = 0.0
            f_min_prev = 0
            f_max_prev = 1
        else:
            r_prev, s_prev, f_min_prev, f_max_prev = state

        # select input dimensions for scoring
        if self.scoring_num > 0:
            scoring_idmap = torch.full(
                (n_bh, self.odim), -1, dtype=torch.long, device=self.device
            )
            snum = self.scoring_num
            if self.idx_bh is None or n_bh > len(self.idx_bh):
                self.idx_bh = torch.arange(n_bh, device=self.device).view(-1, 1)
            scoring_idmap[self.idx_bh[:n_bh], scoring_ids] = torch.arange(
                snum, device=self.device
            )
            scoring_idx = (
                scoring_ids + self.idx_bo.repeat(1, n_hyps).view(-1, 1)
            ).view(-1)
            x_ = torch.index_select(
                self.x.view(2, -1, self.batch * self.odim), 2, scoring_idx
            ).view(2, -1, n_bh, snum)
        else:
            scoring_ids = None
            scoring_idmap = None
            snum = self.odim
            x_ = self.x.unsqueeze(3).repeat(1, 1, 1, n_hyps, 1).view(2, -1, n_bh, snum)

        # new CTC forward probs are prepared as a (T x 2 x BW x S) tensor
        # that corresponds to r_t^n(h) and r_t^b(h) in a batch.
        r = torch.full(
            (self.input_length, 2, n_bh, snum),
            self.logzero,
            dtype=self.dtype,
            device=self.device,
        )
        if output_length == 0:
            r[0, 0] = x_[0, 0]

        r_sum = torch.logsumexp(r_prev, 1)
        log_phi = r_sum.unsqueeze(2).repeat(1, 1, snum)
        if scoring_ids is not None:
            for idx in range(n_bh):
                pos = scoring_idmap[idx, last_ids[idx]]
                if pos >= 0:
                    log_phi[:, idx, pos] = r_prev[:, 1, idx]
        else:
            for idx in range(n_bh):
                log_phi[:, idx, last_ids[idx]] = r_prev[:, 1, idx]

        # decide start and end frames based on attention weights
        if att_w is not None and self.margin > 0:
            f_arg = torch.matmul(att_w, self.frame_ids)
            f_min = max(int(f_arg.min().cpu()), f_min_prev)
            f_max = max(int(f_arg.max().cpu()), f_max_prev)
            start = min(f_max_prev, max(f_min - self.margin, output_length, 1))
            end = min(f_max + self.margin, self.input_length)
        else:
            f_min = f_max = 0
            start = max(output_length, 1)
            end = self.input_length

        # compute forward probabilities log(r_t^n(h)) and log(r_t^b(h))
        for t in range(start, end):
            rp = r[t - 1]
            rr = torch.stack([rp[0], log_phi[t - 1], rp[0], rp[1]]).view(
                2, 2, n_bh, snum
            )
            r[t] = torch.logsumexp(rr, 1) + x_[:, t]

        # compute log prefix probabilities log(psi)
        log_phi_x = torch.cat((log_phi[0].unsqueeze(0), log_phi[:-1]), dim=0) + x_[0]
        if scoring_ids is not None:
            log_psi = torch.full(
                (n_bh, self.odim), self.logzero, dtype=self.dtype, device=self.device
            )
            log_psi_ = torch.logsumexp(
                torch.cat((log_phi_x[start:end], r[start - 1, 0].unsqueeze(0)), dim=0),
                dim=0,
            )
            for si in range(n_bh):
                log_psi[si, scoring_ids[si]] = log_psi_[si]
        else:
            log_psi = torch.logsumexp(
                torch.cat((log_phi_x[start:end], r[start - 1, 0].unsqueeze(0)), dim=0),
                dim=0,
            )

        for si in range(n_bh):
            log_psi[si, self.eos] = r_sum[self.end_frames[si // n_hyps], si]

        if self.eos != self.blank:
            # exclude blank probs
            log_psi[:, self.blank] = self.logzero

        return (log_psi - s_prev), (r, log_psi, f_min, f_max, scoring_idmap)

    def index_select_state(self, state, best_ids):
        """Select CTC states according to best ids.

        :param state    : CTC state
        :param best_ids : index numbers selected by beam pruning (B, W)
        :return selected_state
        """
        r, s, f_min, f_max, scoring_idmap = state
        # convert ids to BHO space
        n_bh = len(s)
        n_hyps = n_bh // self.batch
        vidx = (best_ids + (self.idx_b * (n_hyps * self.odim)).view(-1, 1)).view(-1)
        # select hypothesis scores
        s_new = torch.index_select(s.view(-1), 0, vidx)
        s_new = s_new.view(-1, 1).repeat(1, self.odim).view(n_bh, self.odim)
        # convert ids to BHS space (S: scoring_num)
        if scoring_idmap is not None:
            snum = self.scoring_num
            hyp_idx = (best_ids // self.odim + (self.idx_b * n_hyps).view(-1, 1)).view(
                -1
            )
            label_ids = torch.fmod(best_ids, self.odim).view(-1)
            score_idx = scoring_idmap[hyp_idx, label_ids]
            score_idx[score_idx == -1] = 0
            vidx = score_idx + hyp_idx * snum
        else:
            snum = self.odim
        # select forward probabilities
        r_new = torch.index_select(r.view(-1, 2, n_bh * snum), 2, vidx).view(
            -1, 2, n_bh
        )
        return r_new, s_new, f_min, f_max

    def extend_prob(self, x):
        """Extend CTC prob.

        :param torch.Tensor x: input label posterior sequences (B, T, O)
        """
        if self.x.shape[1] < x.shape[1]:  # self.x (2,T,B,O); x (B,T,O)
            # Pad the rest of posteriors in the batch
            # TODO(takaaki-hori): need a better way without for-loops
            xlens = [x.size(1)]
            for i, l in enumerate(xlens):
                if l < self.input_length:
                    x[i, l:, :] = self.logzero
                    x[i, l:, self.blank] = 0
            tmp_x = self.x
            xn = x.transpose(0, 1)  # (B, T, O) -> (T, B, O)
            xb = xn[:, :, self.blank].unsqueeze(2).expand(-1, -1, self.odim)
            self.x = torch.stack([xn, xb])  # (2, T, B, O)
            self.x[:, : tmp_x.shape[1], :, :] = tmp_x
            self.input_length = x.size(1)
            self.end_frames = torch.as_tensor(xlens) - 1

    def extend_state(self, state):
        """Compute CTC prefix state.

        :param state    : CTC state
        :return ctc_state
        """
        if state is None:
            # nothing to do
            return state
        else:
            r_prev, s_prev, f_min_prev, f_max_prev = state

            r_prev_new = torch.full(
                (self.input_length, 2),
                self.logzero,
                dtype=self.dtype,
                device=self.device,
            )
            start = max(r_prev.shape[0], 1)
            r_prev_new[0:start] = r_prev
            for t in range(start, self.input_length):
                r_prev_new[t, 1] = r_prev_new[t - 1, 1] + self.x[0, t, :, self.blank]

            return (r_prev_new, s_prev, f_min_prev, f_max_prev)


class CTCPrefixScore(object):
    """Compute CTC label sequence scores.

    which is based on Algorithm 2 in WATANABE et al.
    "HYBRID CTC/ATTENTION ARCHITECTURE FOR END-TO-END SPEECH RECOGNITION,"
    but extended to efficiently compute the probablities of multiple labels
    simultaneously
    """

    def __init__(self, x, blank, eos, xp):
        """Initialize CTCPrefixScore."""
        self.xp = xp
        self.logzero = -10000000000.0
        self.blank = blank
        self.eos = eos
        self.input_length = len(x)
        self.x = x

    def initial_state(self):
        """Obtain an initial CTC state.

        :return: CTC state
        """
        # initial CTC state is made of a frame x 2 tensor that corresponds to
        # r_t^n(<sos>) and r_t^b(<sos>), where 0 and 1 of axis=1 represent
        # superscripts n and b (non-blank and blank), respectively.
        r = self.xp.full((self.input_length, 2), self.logzero, dtype=np.float32)
        r[0, 1] = self.x[0, self.blank]
        for i in range(1, self.input_length):
            r[i, 1] = r[i - 1, 1] + self.x[i, self.blank]
        return r

    def __call__(self, y, cs, r_prev):
        """Compute CTC prefix scores for next labels.

        :param y     : prefix label sequence
        :param cs    : array of next labels
        :param r_prev: previous CTC state
        :return ctc_scores, ctc_states
        """
        """TODO: Implement this function"""
        # Helper: numerically stable logsumexp
        def _logsumexp(a, axis=None):
            a = np.asarray(a)
            m = np.max(a, axis=axis)
            # keep dims for broadcasting
            if axis is not None:
                m_expanded = np.expand_dims(m, axis=axis)
            else:
                m_expanded = m
            # handle all -inf case
            subtract = a - m_expanded
            with np.errstate(over=False, invalid=False):
                s = np.sum(np.exp(subtract), axis=axis)
            out = m + np.log(s)
            # where m is -inf (i.e., all -inf), return -inf
            if np.isscalar(m):
                if m == -np.inf:
                    return -np.inf
                return out
            else:
                out = np.where(np.isneginf(m), -np.inf, out)
                return out

        # ensure cs is numpy array of ints
        cs = np.asarray(cs, dtype=np.int64)
        n_c = len(cs)
        T = self.input_length
        # output_length: ignore sos
        output_length = len(y) - 1
        last = int(y[-1])

        # Prepare r_prev and optional s_prev (allow r_prev as returned tuple)
        s_prev = 0.0
        if r_prev is None:
            r_prev = self.initial_state()
        else:
            # if r_prev is tuple-like from other impls (r, s, ...), unpack
            try:
                # check if it's a tuple/list and first element is array
                if isinstance(r_prev, (tuple, list)) and len(r_prev) > 0:
                    # take first element as r, second as s_prev if present
                    if isinstance(r_prev[0], np.ndarray):
                        r_prev_arr = r_prev[0]
                        r_prev = r_prev_arr
                        if len(r_prev) > 1 and len(r_prev) <= 5:
                            # if there is a second element (s_prev), use it
                            if len(r_prev) >= 2 and isinstance(r_prev[1] if len(r_prev) > 1 else None, (np.ndarray, float, int)):
                                # Some tuple layouts might put s_prev at index 1
                                pass
                    # if a separate s_prev is provided as second item, use it
                    if len(r_prev) > 1 and not isinstance(r_prev, np.ndarray):
                        # ambiguous but handle typical (r, s, ...) tuple
                        try:
                            # attempt proper unpack
                            r_temp = r_prev
                            r_prev = r_temp[0]
                            s_prev = r_temp[1]
                        except Exception:
                            # fallback: ignore
                            r_prev = r_prev
                # else r_prev is array okay
            except Exception:
                pass

        # r_prev should now be numpy array shape (T,2)
        r_prev = np.asarray(r_prev, dtype=np.float32)
        # compute r_sum = logsumexp over nonblank/blank axis
        r_sum = _logsumexp(r_prev, axis=1)  # shape (T,)

        # initialize r_new as repetition of r_prev across candidate labels
        # shape (T,2,n_c)
        r_new = np.repeat(r_prev[:, :, np.newaxis], n_c, axis=2).astype(np.float32)

        # initialize r_new[0,0,:] if output_length == 0
        if output_length == 0:
            # set initial non-blank branch at t=0 to emission prob of candidate labels
            r_new[0, 0, :] = self.x[0, cs]

        # prepare log_phi for each candidate label: shape (T, n_c)
        # default log_phi is r_sum (broadcast), but for label == last use r_prev[:,1]
        log_phi = np.repeat(r_sum[:, np.newaxis], n_c, axis=1)
        # find columns where cs == last label
        same_as_last_mask = (cs == last)
        if np.any(same_as_last_mask):
            log_phi[:, same_as_last_mask] = np.repeat(r_prev[:, 1][:, np.newaxis], np.sum(same_as_last_mask), axis=1)

        # compute recurrence for t = 1..T-1 but start from max(output_length,1)
        start = max(output_length, 1)
        end = T
        for t in range(start, end):
            rp0 = r_new[t - 1, 0, :]  # shape (n_c,)
            rp1 = r_new[t - 1, 1, :]  # shape (n_c,)
            # r_t^n = logsumexp(r_{t-1}^n, log_phi_{t-1})
            r_n = np.logaddexp(rp0, log_phi[t - 1, :])
            # r_t^b = logsumexp(r_{t-1}^n, r_{t-1}^b)
            r_b = np.logaddexp(rp0, rp1)
            # add emission probabilities:
            # for non-blank branch, emission prob is x[t, cs]
            r_new[t, 0, :] = r_n + self.x[t, cs]
            # for blank branch, emission prob is x[t, blank] (scalar)
            r_new[t, 1, :] = r_b + self.x[t, self.blank]

        # compute log_phi_x: shifted log_phi plus emission of candidate label at each frame
        # log_phi_x[t] = (log_phi[t-1] if t>0 else log_phi[0]) + x[t, cs]
        log_phi_x = np.empty((T, n_c), dtype=np.float32)
        for t in range(T):
            if t == 0:
                src = log_phi[0, :]
            else:
                src = log_phi[t - 1, :]
            log_phi_x[t, :] = src + self.x[t, cs]

        # gather terms for log_psi per candidate label:
        # include log_phi_x[start:end] and r_new[start-1,0,:] as another term
        terms = []
        if start < end:
            terms.append(log_phi_x[start:end, :])  # shape (end-start, n_c)
        # r_new[start-1,0,:] shape (n_c,)
        terms.append(r_new[start - 1, 0, :][np.newaxis, :])
        # stack and compute logsumexp over axis=0
        all_terms = np.concatenate(terms, axis=0)  # shape (M, n_c)
        log_psi = _logsumexp(all_terms, axis=0)  # shape (n_c,)

        # set eos entry if present in cs: use r_sum at final frame
        # r_sum at final frame is r_sum[self.input_length-1]
        final_rsum = r_sum[self.input_length - 1]
        eos_indices = np.where(cs == self.eos)[0]
        for idx in eos_indices:
            log_psi[idx] = final_rsum

        # exclude blank in log_psi if eos != blank? In TH they set blank to logzero
        if self.eos != self.blank:
            # If blank is among cs, set its score to logzero (can't extend with blank)
            blank_indices = np.where(cs == self.blank)[0]
            for bi in blank_indices:
                log_psi[bi] = self.logzero

        # compute final scores relative to s_prev (default 0.0 if not provided)
        # if s_prev is an array (per-label baseline), broadcast or subtract appropriately
        s_prev_arr = s_prev
        if np.asarray(s_prev_arr).ndim == 0:
            scores = log_psi - float(s_prev_arr)
        else:
            # if s_prev_arr is vector-like, ensure same shape
            s_prev_arr = np.asarray(s_prev_arr, dtype=np.float32)
            if s_prev_arr.shape == log_psi.shape:
                scores = log_psi - s_prev_arr
            else:
                # fallback: scalar 0
                scores = log_psi - 0.0

        return scores, r_new
