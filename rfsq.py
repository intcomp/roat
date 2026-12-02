# Copyright (C) 2024-2025 EPFL & Apple Inc.
# Licensed under the EPFL-Apple Sample Code License (Non-Commercial).

from pathlib import Path

import dill
import hydra
import torch
from torch import nn

from oat.common.hydra_util import register_new_resolvers
from oat.tokenizer.oat.quantizer.fsq import FSQ
from oat.tokenizer.oat.tokenizer import OATTok, pad_token_seq


class RFSQ(nn.Module):
    """Two-stage residual FSQ with a learned affine transform on the residual."""

    def __init__(self, levels: list[int], latent_horizon: int):
        super().__init__()
        self.stage1 = FSQ(levels=levels)
        self.stage2 = FSQ(levels=levels)
        self.latent_horizon = latent_horizon
        self.token_seq_len = 2 * latent_horizon
        self.codebook_size = self.stage1.codebook_size
        self.mu2 = nn.Parameter(torch.zeros(1, 1, self.stage1.dim))
        self.log_sigma2 = nn.Parameter(torch.zeros_like(self.mu2))

    def sigma2(self) -> torch.Tensor:
        return self.log_sigma2.exp().clamp(min=1e-4, max=100.0)

    @torch.compiler.disable
    def forward(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base, base_ids = self.stage1(latents)
        sigma = self.sigma2()
        residual = (latents.float() - base - self.mu2) / sigma
        residual_codes, residual_ids = self.stage2(residual)
        quantized_residual = residual_codes * sigma + self.mu2
        return base + quantized_residual, torch.cat((base_ids, residual_ids), dim=-1)

    def residual_from_ids(self, indices: torch.Tensor) -> torch.Tensor:
        return self.stage2.indices_to_embedding(indices) * self.sigma2() + self.mu2

    def indices_to_embedding(
        self, indices: torch.Tensor, token_lens: list[int]
    ) -> torch.Tensor:
        """Decode padded stage-major IDs using the actual prefix length of each row."""
        horizon = self.latent_horizon
        base = self.stage1.indices_to_embedding(indices[:, :horizon])
        residual = self.residual_from_ids(indices[:, horizon:])
        lengths = torch.as_tensor(token_lens, device=indices.device)[:, None, None]
        positions = torch.arange(horizon, device=indices.device)[None, :, None]
        return torch.where(positions < lengths, base, 0.0) + torch.where(
            positions + horizon < lengths, residual, 0.0
        )


class RFSQTokenizer(OATTok):
    """OAT encoder and decoder with two IDs per latent position."""

    @property
    def token_seq_len(self) -> int:
        return self.quantizer.token_seq_len

    def detokenize(self, tokens, token_lens: list[int] | None = None) -> torch.Tensor:
        if isinstance(tokens, torch.Tensor):
            if tokens.ndim == 1:
                tokens = tokens.unsqueeze(0)
            inferred_lens = [tokens.shape[1]] * tokens.shape[0]
            if not 1 <= tokens.shape[1] <= self.token_seq_len:
                raise ValueError(f"Expected up to {self.token_seq_len} tokens per row")
            tokens = pad_token_seq(tokens, self.token_seq_len)
        else:
            rows = [
                torch.as_tensor(row, device=self.device, dtype=torch.long).reshape(1, -1)
                for row in tokens
            ]
            inferred_lens = [row.shape[1] for row in rows]
            if not rows or any(not 1 <= length <= self.token_seq_len for length in inferred_lens):
                raise ValueError(f"Expected up to {self.token_seq_len} tokens per row")
            tokens = torch.cat([pad_token_seq(row, self.token_seq_len) for row in rows])
        lengths = inferred_lens if token_lens is None else token_lens
        if len(lengths) != len(inferred_lens) or any(
            not 1 <= length <= available for length, available in zip(lengths, inferred_lens)
        ):
            raise ValueError("Token lengths must match the batch and fit in the provided rows")
        latents = self.quantizer.indices_to_embedding(tokens, lengths)
        return self.decode(latents, eval_keep_k=[min(length, self.latent_horizon) for length in lengths])

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path):
        """Load the EMA tokenizer from a training checkpoint, including the reference run."""
        register_new_resolvers()
        with Path(checkpoint).open("rb") as file:
            payload = torch.load(file, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        tokenizer = hydra.utils.instantiate(
            cfg.tokenizer,
            _target_="rfsq.RFSQTokenizer",
            quantizer={"_target_": "rfsq.RFSQ"},
        )
        state_key = "ema_model" if cfg.training.use_ema else "model"
        tokenizer.load_state_dict(payload["state_dicts"][state_key])
        return tokenizer.eval()
