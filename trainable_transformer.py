"""
Transformer treinável em PyTorch reutilizando EncoderBlock e DecoderBlock do Lab 04.
Os blocos Lab 04 são encapsulados em nn.Module para uso com nn.ModuleList.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
import torch.nn as nn

from lab4_transformer_complete_from_scratch import (
    DecoderBlock,
    DecoderBlockParams,
    EncoderBlock,
    EncoderBlockParams,
    TransformerConfig,
)


def build_sinusoidal_pe(max_len: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, device=device, dtype=dtype)
    position = torch.arange(0, max_len, dtype=dtype, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=dtype, device=device) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def _rand_W(rng: np.random.Generator, scale: float, shape: tuple[int, ...]) -> nn.Parameter:
    t = torch.tensor(rng.standard_normal(shape).astype(np.float32) * scale)
    return nn.Parameter(t)


class EncoderBlockModule(nn.Module):
    """Envolve EncoderBlock do Lab 04; parâmetros registados como filhos deste módulo."""

    def __init__(self, rng: np.random.Generator, scale: float, d_model: int, d_k: int, d_ff: int):
        super().__init__()
        self.Wq = _rand_W(rng, scale, (d_model, d_k))
        self.Wk = _rand_W(rng, scale, (d_model, d_k))
        self.Wv = _rand_W(rng, scale, (d_model, d_model))
        self.W1 = _rand_W(rng, scale, (d_model, d_ff))
        self.W2 = _rand_W(rng, scale, (d_ff, d_model))
        self.b1 = nn.Parameter(torch.zeros(d_ff, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.ln1_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.ln1_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.ln2_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.ln2_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        p = EncoderBlockParams(
            Wq=self.Wq,
            Wk=self.Wk,
            Wv=self.Wv,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            ln1_gamma=self.ln1_gamma,
            ln1_beta=self.ln1_beta,
            ln2_gamma=self.ln2_gamma,
            ln2_beta=self.ln2_beta,
        )
        self._block = EncoderBlock(p, d_k=d_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._block.forward(x)


class DecoderBlockModule(nn.Module):
    """Envolve DecoderBlock do Lab 04."""

    def __init__(self, rng: np.random.Generator, scale: float, d_model: int, d_k: int, d_ff: int):
        super().__init__()
        self.Wq_self = _rand_W(rng, scale, (d_model, d_k))
        self.Wk_self = _rand_W(rng, scale, (d_model, d_k))
        self.Wv_self = _rand_W(rng, scale, (d_model, d_model))
        self.Wq_cross = _rand_W(rng, scale, (d_model, d_k))
        self.Wk_cross = _rand_W(rng, scale, (d_model, d_k))
        self.Wv_cross = _rand_W(rng, scale, (d_model, d_model))
        self.W1 = _rand_W(rng, scale, (d_model, d_ff))
        self.W2 = _rand_W(rng, scale, (d_ff, d_model))
        self.b1 = nn.Parameter(torch.zeros(d_ff, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.ln1_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.ln1_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.ln2_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.ln2_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.ln3_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.ln3_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        p = DecoderBlockParams(
            Wq_self=self.Wq_self,
            Wk_self=self.Wk_self,
            Wv_self=self.Wv_self,
            Wq_cross=self.Wq_cross,
            Wk_cross=self.Wk_cross,
            Wv_cross=self.Wv_cross,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            ln1_gamma=self.ln1_gamma,
            ln1_beta=self.ln1_beta,
            ln2_gamma=self.ln2_gamma,
            ln2_beta=self.ln2_beta,
            ln3_gamma=self.ln3_gamma,
            ln3_beta=self.ln3_beta,
        )
        self._block = DecoderBlock(p, d_k=d_k)

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self._block.forward(y, z)


class TrainableTransformer(nn.Module):
    """
    Mesma topologia do Lab 04, com tensores PyTorch e gradientes.
    Retorna logits (sem softmax) para CrossEntropyLoss.
    """

    def __init__(
        self,
        vocab_size: int,
        config: TransformerConfig,
        pad_id: int,
        eos_id: int,
        seed: int = 42,
    ):
        super().__init__()
        self.cfg = config
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.vocab_size = vocab_size

        rng = np.random.default_rng(seed)
        scale = 0.1
        d_model = config.d_model
        d_k = config.d_k
        d_ff = config.d_ff

        self.embeddings = nn.Parameter(
            torch.tensor(rng.standard_normal((vocab_size, d_model)).astype(np.float32) * scale)
        )
        pe = build_sinusoidal_pe(config.max_seq_len, d_model, torch.device("cpu"), torch.float32)
        self.register_buffer("pos_encoding", pe)

        self.encoder_blocks = nn.ModuleList(
            EncoderBlockModule(rng, scale, d_model, d_k, d_ff) for _ in range(config.n_encoder_layers)
        )
        self.decoder_blocks = nn.ModuleList(
            DecoderBlockModule(rng, scale, d_model, d_k, d_ff) for _ in range(config.n_decoder_layers)
        )

        self.W_vocab = nn.Parameter(torch.tensor(rng.standard_normal((d_model, vocab_size)).astype(np.float32) * scale))
        self.b_vocab = nn.Parameter(torch.zeros(vocab_size, dtype=torch.float32))
        # Sem viés artificial no EOS: um bias alto fazia o greedy prever <EOS> logo após [START].

    def forward(self, encoder_input_ids: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        """
        encoder_input_ids: (B, src_len)
        decoder_input_ids: (B, tgt_len)
        Retorna logits: (B, tgt_len, vocab_size)
        """
        pe = self.pos_encoding

        src_len = encoder_input_ids.size(1)
        x = self.embeddings[encoder_input_ids] + pe[:src_len].unsqueeze(0)
        for block in self.encoder_blocks:
            x = block(x)
        z = x

        tgt_len = decoder_input_ids.size(1)
        y = self.embeddings[decoder_input_ids] + pe[:tgt_len].unsqueeze(0)
        for block in self.decoder_blocks:
            y = block(y, z)

        logits = y @ self.W_vocab + self.b_vocab
        return logits

    @torch.no_grad()
    def greedy_decode(
        self,
        encoder_input_ids: torch.Tensor,
        start_id: int,
        eos_id: int,
        max_steps: int,
        pad_id: int | None = None,
        repetition_penalty: float = 1.2,
        min_steps_before_eos: int = 4,
    ) -> List[int]:
        """
        encoder_input_ids: (src_len,) no device do modelo.
        repetition_penalty: desincentiva repetir tokens já gerados (evita laços tipo 'mmmm').
        min_steps_before_eos: não permite <EOS> até haver pelo menos N tokens após [START].
        """
        self.eval()
        device = next(self.parameters()).device
        pad = self.pad_id if pad_id is None else pad_id
        enc = encoder_input_ids.unsqueeze(0).to(device)
        dec: List[int] = [start_id]
        pen = repetition_penalty
        for _ in range(max_steps):
            dec_t = torch.tensor([dec], device=device, dtype=torch.long)
            logits = self.forward(enc, dec_t)
            last = logits[0, -1, :].clone()
            last[pad] = float("-inf")
            if len(dec) > 1:
                last[start_id] = float("-inf")
            if len(dec) - 1 < min_steps_before_eos:
                last[eos_id] = float("-inf")
            if pen != 1.0 and dec:
                for tid in set(dec):
                    if tid in (pad, start_id):
                        continue
                    v = last[tid]
                    last[tid] = torch.where(v < 0, v * pen, v / pen)
            # Impede três tokens iguais seguidos (ex.: laço em "m")
            if len(dec) >= 2 and dec[-1] == dec[-2]:
                last[dec[-1]] = float("-inf")
            next_id = int(last.argmax().item())
            dec.append(next_id)
            if next_id == eos_id:
                break
        return dec
