"""
Tarefas 1 e 2 (Lab 05): carregar subset do Hugging Face e tokenizar com transformers.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, MarianTokenizer


def _get_text(row: Any, key: str) -> str:
    """Suporta colunas diretas (en/de) ou aninhadas em translation."""
    if key in row:
        return row[key]
    trans = row.get("translation")
    if isinstance(trans, dict) and key in trans:
        return trans[key]
    raise KeyError(f"Chave '{key}' não encontrada no exemplo do dataset.")


def build_tokenizer(model_name: str = "Helsinki-NLP/opus-mt-en-de") -> Tuple[Any, int, int, int]:
    """
    Tokenizador do par en-de (Marian, vocabulário menor que BERT multilingue).
    Tenta AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de"); se a versão do
    transformers não suportar Marian em AutoTokenizer, usa MarianTokenizer no mesmo checkpoint.
    Retorna (tokenizer, start_id, eos_id, pad_id).
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except ValueError:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
    special = {"additional_special_tokens": ["[START]", "[EOS]"]}
    num_added = tokenizer.add_special_tokens(special)
    if num_added < 2:
        raise RuntimeError("Falha ao adicionar [START] e [EOS] ao tokenizador.")
    start_id = int(tokenizer.convert_tokens_to_ids("[START]"))
    eos_id = int(tokenizer.convert_tokens_to_ids("[EOS]"))
    if start_id == tokenizer.unk_token_id or eos_id == tokenizer.unk_token_id:
        raise RuntimeError("[START] ou [EOS] mapearam para UNK; verifique add_special_tokens.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token
    pad_id = int(tokenizer.pad_token_id)
    return tokenizer, start_id, eos_id, pad_id


def load_multi30k_subset(
    n_samples: int = 1000,
    src_key: str = "en",
    tgt_key: str = "de",
) -> Dataset:
    ds = load_dataset("bentrevett/multi30k", split="train")
    return ds.select(range(min(n_samples, len(ds))))


def encode_pair(
    tokenizer: Any,
    src_text: str,
    tgt_text: str,
    start_id: int,
    eos_id: int,
    max_src_len: int,
    max_tgt_len: int,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Encoder: apenas tokens da língua fonte (sem START/EOS obrigatórios no enunciado da fonte).
    Decoder: [START] + tgt + [EOS]; teacher forcing:
      decoder_input = sequência até penúltimo
      labels = sequência deslocada (prever próximo token)
    Comprimentos máximos respeitados antes do padding em batch.
    """
    src_enc = tokenizer(
        src_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_src_len,
    )
    src_ids: List[int] = src_enc["input_ids"]

    tgt_enc = tokenizer(
        tgt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max(1, max_tgt_len - 2),
    )
    tgt_ids: List[int] = tgt_enc["input_ids"]
    full_tgt = [start_id] + tgt_ids + [eos_id]

    if len(full_tgt) > max_tgt_len:
        full_tgt = full_tgt[:max_tgt_len]
        if full_tgt[-1] != eos_id:
            full_tgt[-1] = eos_id

    decoder_input = full_tgt[:-1]
    labels = full_tgt[1:]
    return src_ids, decoder_input, labels


def pad_sequences(seqs: List[List[int]], pad_id: int, max_len: int | None = None) -> torch.Tensor:
    if max_len is None:
        max_len = max(len(s) for s in seqs)
    out = []
    for s in seqs:
        s = s[:max_len]
        out.append(s + [pad_id] * (max_len - len(s)))
    return torch.tensor(out, dtype=torch.long)


def build_tensors_from_split(
    dataset: Dataset,
    tokenizer: Any,
    start_id: int,
    eos_id: int,
    pad_id: int,
    max_src_len: int,
    max_tgt_len: int,
    src_key: str = "en",
    tgt_key: str = "de",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src_batch: List[List[int]] = []
    dec_in_batch: List[List[int]] = []
    labels_batch: List[List[int]] = []

    for row in dataset:
        s, d_in, lab = encode_pair(
            tokenizer,
            _get_text(row, src_key),
            _get_text(row, tgt_key),
            start_id,
            eos_id,
            max_src_len,
            max_tgt_len,
        )
        src_batch.append(s)
        dec_in_batch.append(d_in)
        labels_batch.append(lab)

    enc = pad_sequences(src_batch, pad_id, max_src_len)
    dec_in = pad_sequences(dec_in_batch, pad_id, max_tgt_len - 1)
    labels = pad_sequences(labels_batch, pad_id, max_tgt_len - 1)
    return enc, dec_in, labels
