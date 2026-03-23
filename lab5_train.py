"""
Laboratório 05: treino fim-a-fim com dataset real, loop Adam + CrossEntropy,
e teste de overfitting (geração auto-regressiva).
"""

from __future__ import annotations

import argparse
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_hf import build_tensors_from_split, build_tokenizer, load_multi30k_subset
from lab4_transformer_complete_from_scratch import TransformerConfig
from trainable_transformer import TrainableTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def run_training(
    epochs: int = 15,
    batch_size: int = 16,
    n_samples: int = 1000,
    lr: float = 3e-4,
    max_src_len: int = 64,
    max_tgt_len: int = 64,
    grad_clip: float = 1.0,
) -> None:
    set_seed(42)
    device = torch.device("cpu")
    print(f"Dispositivo: {device} (forçado para CPU no Lab 05)")

    tokenizer, start_id, eos_id, pad_id = build_tokenizer()
    vocab_size = len(tokenizer)
    print(f"Vocabulário (tokenizer): {vocab_size} | START={start_id} EOS={eos_id} PAD={pad_id}")

    raw = load_multi30k_subset(n_samples=n_samples)
    enc_ids, dec_in, labels = build_tensors_from_split(
        raw,
        tokenizer,
        start_id,
        eos_id,
        pad_id,
        max_src_len=max_src_len,
        max_tgt_len=max_tgt_len,
    )
    print(f"Amostras: {enc_ids.size(0)} | shapes enc={tuple(enc_ids.shape)} dec_in={tuple(dec_in.shape)}")

    # d_model=128, h=4 no enunciado: usamos d_k = d_model // 4 (projeção de atenção)
    cfg = TransformerConfig(
        d_model=128,
        d_k=32,
        d_ff=512,
        n_encoder_layers=2,
        n_decoder_layers=2,
        max_seq_len=max(max_src_len, max_tgt_len) + 8,
    )
    model = TrainableTransformer(
        vocab_size=vocab_size,
        config=cfg,
        pad_id=pad_id,
        eos_id=eos_id,
        seed=42,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    enc_ids = enc_ids.to(device)
    dec_in = dec_in.to(device)
    labels = labels.to(device)
    loader = DataLoader(
        TensorDataset(enc_ids, dec_in, labels),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        n_batches = 0
        for b_enc, b_dec, b_lab in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(b_enc, b_dec)
            loss = criterion(logits.permute(0, 2, 1), b_lab)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg = total_loss / max(n_batches, 1)
        print(f"Época {epoch:02d}/{epochs} — loss médio: {avg:.4f}", flush=True)

    if avg > 4.0:
        print(
            "\nNota: com loss acima de ~4 o modelo ainda não memorizou bem; "
            "a geração greedy pode ser ruidosa. Tente --epochs 30–80 neste subset pequeno "
            "(ou --lr 5e-4 se ainda estiver em 3e-4).\n",
            flush=True,
        )

    # --- Tarefa 4: prova de overfitting em uma frase do treino ---
    idx = 0
    sample_enc = enc_ids[idx].cpu()
    sample_row = raw[idx]
    ref_tgt = sample_row["de"]

    model.eval()
    with torch.no_grad():
        e0 = enc_ids[idx : idx + 1]
        d0 = dec_in[idx : idx + 1]
        y0 = labels[idx : idx + 1]
        logits_tf = model(e0, d0)
        pred = logits_tf.argmax(dim=-1)
        mask = y0 != pad_id
        n_ok = int(((pred == y0) & mask).sum().item())
        n_tot = int(mask.sum().item())
        print(
            f"Diagnóstico teacher forcing (exemplo idx={idx}): "
            f"{n_ok}/{n_tot} tokens previstos corretamente (prefixo dourado no decoder).\n",
            flush=True,
        )

    generated_ids = model.greedy_decode(
        sample_enc,
        start_id=start_id,
        eos_id=eos_id,
        max_steps=max_tgt_len + 8,
        pad_id=pad_id,
        repetition_penalty=1.35,
        min_steps_before_eos=max(4, max_tgt_len // 4),
    )
    generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)
    generated_str = tokenizer.convert_tokens_to_string(generated_tokens)

    print()
    print("=" * 70)
    print("Teste de overfitting (frase vista no treino)")
    print("=" * 70)
    print(f"Fonte (en): {sample_row['en']}")
    print(f"Referência (de): {ref_tgt}")
    print(f"IDs gerados: {generated_ids}")
    print(f"Tokens: {' '.join(generated_tokens)}")
    print(f"Texto decodificado (aprox.): {generated_str}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Lab 05 — treino Transformer (HF + PyTorch)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-src-len", type=int, default=64)
    p.add_argument("--max-tgt-len", type=int, default=64)
    p.add_argument("--grad-clip", type=float, default=1.0, help="0 desativa clip de gradiente")
    args = p.parse_args()
    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_samples=args.n_samples,
        lr=args.lr,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        grad_clip=args.grad_clip,
    )


if __name__ == "__main__":
    main()
