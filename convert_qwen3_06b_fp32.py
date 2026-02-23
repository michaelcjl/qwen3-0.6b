#!/usr/bin/env python3
# Export Qwen3-0.6B HF weights to a single float32 blob for a llama2.c-like C runtime.
#
# Output layout:
#   [Header struct (little-endian)] then float32 weights in fixed order.
#
# Weight order:
#   token_embedding_table: [vocab, hidden]
#   for l in layers:
#     rms_att_weight: [hidden]
#     wqkv: [q_dim + 2*kv_dim, hidden]  (concat of q_proj, k_proj, v_proj along out dim)
#     wo: [hidden, q_dim]
#     rms_ffn_weight: [hidden]
#     w1 (gate_proj): [intermediate, hidden]
#     w3 (up_proj):   [intermediate, hidden]
#     w2 (down_proj): [hidden, intermediate]
#   rms_final_weight: [hidden]
#   lm_head: [vocab, hidden]

import argparse
import json
import os
import struct

import torch
from transformers import AutoModelForCausalLM


MAGIC = 0x716F776E3362696E  # "qown3bin"-ish, just a marker


def write_f32(f, t: torch.Tensor, name: str):
    if t.dtype != torch.float32:
        t = t.float()
    t = t.contiguous().cpu()
    f.write(t.numpy().tobytes(order="C"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default="qwen3-0.6b-fp32.bin")
    args = ap.parse_args()

    m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, device_map="cpu")
    m.eval()
    sd = m.state_dict()

    cfg = m.config
    hidden = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    q_heads = int(cfg.num_attention_heads)
    kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", hidden // q_heads))
    vocab = int(cfg.vocab_size)
    max_seq = int(cfg.max_position_embeddings)
    eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))

    # Derived dims from observed shapes (safer than trusting config if inconsistent)
    q_w = sd["model.layers.0.self_attn.q_proj.weight"]
    k_w = sd["model.layers.0.self_attn.k_proj.weight"]
    v_w = sd["model.layers.0.self_attn.v_proj.weight"]
    q_dim = int(q_w.shape[0])
    kv_dim = int(k_w.shape[0])

    assert q_w.shape == (q_dim, hidden)
    assert k_w.shape == (kv_dim, hidden)
    assert v_w.shape == (kv_dim, hidden)

    o_w = sd["model.layers.0.self_attn.o_proj.weight"]
    assert o_w.shape == (hidden, q_dim)

    # Header: little-endian, fixed-size
    # uint64 magic
    # int32 version
    # int32 hidden, n_layers, vocab, max_seq
    # int32 q_heads, kv_heads, head_dim
    # int32 q_dim, kv_dim, intermediate
    # float32 rms_eps
    # float32 rope_theta
    header = struct.pack(
        "<Qiiiiiiiiiiiff",
        MAGIC,
        1,
        hidden,
        n_layers,
        vocab,
        max_seq,
        q_heads,
        kv_heads,
        head_dim,
        q_dim,
        kv_dim,
        int(cfg.intermediate_size),
        eps,
        rope_theta,
    )

    with open(args.out, "wb") as f:
        f.write(header)

        write_f32(f, sd["model.embed_tokens.weight"], "embed")

        for l in range(n_layers):
            prefix = f"model.layers.{l}."
            write_f32(f, sd[prefix + "input_layernorm.weight"], f"rms_att.{l}")

            wq = sd[prefix + "self_attn.q_proj.weight"]
            wk = sd[prefix + "self_attn.k_proj.weight"]
            wv = sd[prefix + "self_attn.v_proj.weight"]
            wqkv = torch.cat([wq, wk, wv], dim=0)
            write_f32(f, wqkv, f"wqkv.{l}")

            write_f32(f, sd[prefix + "self_attn.o_proj.weight"], f"wo.{l}")

            write_f32(f, sd[prefix + "post_attention_layernorm.weight"], f"rms_ffn.{l}")
            write_f32(f, sd[prefix + "mlp.gate_proj.weight"], f"w1.{l}")
            write_f32(f, sd[prefix + "mlp.up_proj.weight"], f"w3.{l}")
            write_f32(f, sd[prefix + "mlp.down_proj.weight"], f"w2.{l}")

        write_f32(f, sd["model.norm.weight"], "rms_final")
        # Option A: store lm_head explicitly
        write_f32(f, sd["lm_head.weight"], "lm_head")

    print("wrote", args.out)
    print("hidden", hidden, "layers", n_layers, "vocab", vocab, "max_seq", max_seq)
    print("q_heads", q_heads, "kv_heads", kv_heads, "head_dim", head_dim, "q_dim", q_dim, "kv_dim", kv_dim)


if __name__ == "__main__":
    main()
