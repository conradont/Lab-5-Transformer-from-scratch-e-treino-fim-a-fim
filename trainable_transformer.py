"""
Transformer treinável em PyTorch reutilizando EncoderBlock e DecoderBlock do Lab 04.
Os pesos são nn.Parameter; o forward chama as mesmas classes e funções do módulo lab4.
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

        self.encoder_blocks: List[EncoderBlock] = []
        self.decoder_blocks: List[DecoderBlock] = []

        enc_params: List[nn.Parameter] = []
        dec_params: List[nn.Parameter] = []

        for _ in range(config.n_encoder_layers):
            p = self._torch_encoder_block_params(rng, scale, d_model, d_k, d_ff)
            enc_params.extend(self._params_from_encoder(p))
            self.encoder_blocks.append(EncoderBlock(p, d_k=d_k))

        for _ in range(config.n_decoder_layers):
            p = self._torch_decoder_block_params(rng, scale, d_model, d_k, d_ff)
            dec_params.extend(self._params_from_decoder(p))
            self.decoder_blocks.append(DecoderBlock(p, d_k=d_k))

        self.encoder_param_list = nn.ParameterList(enc_params)
        self.decoder_param_list = nn.ParameterList(dec_params)

        self.W_vocab = nn.Parameter(torch.tensor(rng.standard_normal((d_model, vocab_size)).astype(np.float32) * scale))
        self.b_vocab = nn.Parameter(torch.zeros(vocab_size, dtype=torch.float32))
        with torch.no_grad():
            self.b_vocab[eos_id] = 5.0

    @staticmethod
    def _params_from_encoder(p: EncoderBlockParams) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for name in [
            "Wq", "Wk", "Wv", "W1", "b1", "W2", "b2",
            "ln1_gamma", "ln1_beta", "ln2_gamma", "ln2_beta",
        ]:
            out.append(getattr(p, name))  # type: ignore[arg-type]
        return out

    @staticmethod
    def _params_from_decoder(p: DecoderBlockParams) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for name in [
            "Wq_self", "Wk_self", "Wv_self",
            "Wq_cross", "Wk_cross", "Wv_cross",
            "W1", "b1", "W2", "b2",
            "ln1_gamma", "ln1_beta", "ln2_gamma", "ln2_beta", "ln3_gamma", "ln3_beta",
        ]:
            out.append(getattr(p, name))  # type: ignore[arg-type]
        return out

    def _torch_encoder_block_params(
        self, rng: np.random.Generator, scale: float, d_model: int, d_k: int, d_ff: int
    ) -> EncoderBlockParams:
        def W(shape):
            t = torch.tensor(rng.standard_normal(shape).astype(np.float32) * scale)
            return nn.Parameter(t)

        Wq, Wk = W((d_model, d_k)), W((d_model, d_k))
        Wv = W((d_model, d_model))
        W1, W2 = W((d_model, d_ff)), W((d_ff, d_model))
        b1 = nn.Parameter(torch.zeros(d_ff, dtype=torch.float32))
        b2 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        ln1_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        ln1_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        ln2_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        ln2_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        return EncoderBlockParams(
            Wq=Wq, Wk=Wk, Wv=Wv, W1=W1, b1=b1, W2=W2, b2=b2,
            ln1_gamma=ln1_gamma, ln1_beta=ln1_beta, ln2_gamma=ln2_gamma, ln2_beta=ln2_beta,
        )

    def _torch_decoder_block_params(
        self, rng: np.random.Generator, scale: float, d_model: int, d_k: int, d_ff: int
    ) -> DecoderBlockParams:
        def W(shape):
            t = torch.tensor(rng.standard_normal(shape).astype(np.float32) * scale)
            return nn.Parameter(t)

        Wq_self, Wk_self = W((d_model, d_k)), W((d_model, d_k))
        Wv_self = W((d_model, d_model))
        Wq_cross, Wk_cross = W((d_model, d_k)), W((d_model, d_k))
        Wv_cross = W((d_model, d_model))
        W1, W2 = W((d_model, d_ff)), W((d_ff, d_model))
        b1 = nn.Parameter(torch.zeros(d_ff, dtype=torch.float32))
        b2 = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        ln1_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        ln1_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        ln2_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        ln2_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        ln3_gamma = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        ln3_beta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        return DecoderBlockParams(
            Wq_self=Wq_self, Wk_self=Wk_self, Wv_self=Wv_self,
            Wq_cross=Wq_cross, Wk_cross=Wk_cross, Wv_cross=Wv_cross,
            W1=W1, b1=b1, W2=W2, b2=b2,
            ln1_gamma=ln1_gamma, ln1_beta=ln1_beta,
            ln2_gamma=ln2_gamma, ln2_beta=ln2_beta,
            ln3_gamma=ln3_gamma, ln3_beta=ln3_beta,
        )

    def forward(self, encoder_input_ids: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        """
        encoder_input_ids: (B, src_len)
        decoder_input_ids: (B, tgt_len)
        Retorna logits: (B, tgt_len, vocab_size)
        """
        pe = self.pos_encoding

        # Encoder
        src_len = encoder_input_ids.size(1)
        X = self.embeddings[encoder_input_ids] + pe[:src_len].unsqueeze(0)
        for block in self.encoder_blocks:
            X = block.forward(X)
        Z = X

        # Decoder
        tgt_len = decoder_input_ids.size(1)
        Y = self.embeddings[decoder_input_ids] + pe[:tgt_len].unsqueeze(0)
        for block in self.decoder_blocks:
            Y = block.forward(Y, Z)

        logits = Y @ self.W_vocab + self.b_vocab
        return logits

    @torch.no_grad()
    def greedy_decode(
        self,
        encoder_input_ids: torch.Tensor,
        start_id: int,
        eos_id: int,
        max_steps: int,
    ) -> List[int]:
        """encoder_input_ids: (src_len,) no device do modelo."""
        self.eval()
        device = next(self.parameters()).device
        enc = encoder_input_ids.unsqueeze(0).to(device)
        dec = [start_id]
        for _ in range(max_steps):
            dec_t = torch.tensor([dec], device=device, dtype=torch.long)
            logits = self.forward(enc, dec_t)
            next_id = int(logits[0, -1, :].argmax().item())
            dec.append(next_id)
            if next_id == eos_id:
                break
        return dec
