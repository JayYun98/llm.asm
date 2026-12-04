#!/usr/bin/env python3
"""Check a Qwen3.5 .asmbin v3 against its HF checkpoint, without the exporter or kernel.

Checks the descriptor ranges, tensor layout and dequantized Q8_0/Q4_0 values,
and the exact fp32 tensors. Needs NumPy and the shared safetensors reader.
"""
import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

from export_weights import Checkpoint
from qwen35.wire import row_size, unpack_rows


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def verify(model, source, tokenizer, ck):
    mm = np.memmap(model, dtype=np.uint8, mode="r")
    require(len(mm) >= 256, "truncated v3 header")
    u32 = lambda off: struct.unpack_from("<I", mm, off)[0]
    u64 = lambda off: struct.unpack_from("<Q", mm, off)[0]
    require(bytes(mm[:4]) == b"ASML" and u32(4) == 3, "magic/version")
    require(u64(104) == len(mm), "file size")
    require(not any(mm[112:128]) and not u32(172) and not any(mm[224:256]), "reserved header bytes")

    outer = json.loads((source / "config.json").read_text())
    cfg = outer.get("text_config", outer)
    dim, ff, layers, nh, nkv, hd, vocab = struct.unpack_from("<7I", mm, 8)
    require((dim, ff, layers, nh, nkv, hd, vocab) ==
            tuple(cfg[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                                   "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")),
            "header dimensions vs config")
    types = cfg.get("layer_types") or ["full_attention"] * layers
    require(u64(136) == sum(1 << l for l, t in enumerate(types) if t == "linear_attention"), "layer_type_mask")
    lh, lv, kd, vd, conv_k = struct.unpack_from("<5I", mm, 144)
    require((lh, lv, kd, vd, conv_k) == tuple(cfg.get(k, 0) for k in (
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "linear_conv_kernel_dim")), "DeltaNet geometry vs config")
    rope = cfg.get("rope_parameters", {})
    require(u32(164) == int(hd * rope.get("partial_rotary_factor", 1.0)), "rot_dim vs config")
    flags, flags2 = u32(60), u32(168)
    gate = bool(cfg.get("attn_output_gate", False))
    tied = bool(outer.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True)))
    require(flags & ~7 == 0 and flags & 2 and bool(flags & 1) == tied, "flags vs config")
    require(flags2 & ~4 == (2 | int(gate)), "flags2 vs config")
    scale_bytes = 2 if flags & 4 else 4
    head = u64(216)
    require(bool(head) != tied and (not head or flags2 & 4), "lm_head offset/capability")
    require(u64(88) == 0, "v3 layer stride")

    regions = [(0, 256, "header")]

    def region(name, off, size):
        require(off % 64 == 0 and 256 <= off <= len(mm) - size, f"{name}: invalid offset or extent")
        regions.append((off, off + size, name))

    table = u64(128)
    region("descriptors", table, layers * 136)
    descs = [struct.unpack_from("<II16Q", mm, table + l * 136) for l in range(layers)]
    require(u64(80) == descs[0][2], "off_layers")
    stats = {}

    def hf(name, r0=0, r1=None):
        name = "model.language_model." + name
        return ck.read_rows_f32(name, r0, ck.shape(name)[0] if r1 is None else r1)

    def compare_matrix(name, off, m, k, read, code=0):
        stride = row_size(k, code, scale_bytes)
        region(name, off, m * stride)
        count, abs_max, rel_max = stats.get(code, (0, 0.0, 0.0))
        err_sq = weight_sq = 0.0
        chunk = min(4096, (1 << 20) // k)
        for i in range(0, m, chunk):
            j = min(i + chunk, m)
            ref = read(i, j).reshape(j - i, k // 32, 32)
            codes, scales = unpack_rows(mm[off + i * stride:off + j * stride], k, code, scale_bytes)
            require(np.isfinite(scales).all(), f"{name}: non-finite scales at row {i}")
            d = scales.astype(np.float32)[..., None]
            amax = np.max(np.abs(ref), axis=-1, keepdims=True)
            qmin = -8 if code == 2 else -127
            qmax = 7 if code == 2 else 127
            values = codes * d
            lo, hi = np.minimum(qmin * d, qmax * d), np.maximum(qmin * d, qmax * d)
            clipped = np.clip(ref, lo, hi)
            require(np.all(np.abs(values - clipped) <= np.abs(d) * 0.5 + amax * 1e-6),
                    f"{name}: codes are not nearest to the source with the stored scales (row {i})")
            err = values - ref
            if code == 0:
                require(np.array_equal(scales, (amax[..., 0] / 127).astype(scales.dtype)),
                        f"{name}: wrong Q8_0 block scales at row {i}")
                require(np.all(codes >= -127), f"{name}: invalid -128 Q8_0 code")
            else:
                # Independent max/-8 oracle. RMSE search includes this candidate and
                # may improve it; allow the change from rounding scales to fp16.
                peak = np.take_along_axis(ref, np.abs(ref).argmax(axis=-1, keepdims=True), axis=-1)
                base_d = peak * (-1 / 8)
                base_q = np.clip(np.rint(ref / np.where(base_d == 0, 1.0, base_d)), -8, 7)
                base_err = np.linalg.norm(ref - base_q * base_d, axis=-1)
                budget = np.sqrt(32) * (amax[..., 0] / 256 + 2 ** -22)
                require(np.all(np.linalg.norm(err, axis=-1) <= base_err + budget),
                        f"{name}: Q4_0 block error exceeds max/-8 plus fp16 rounding (row {i})")
            abs_max = max(abs_max, float(np.abs(err).max()))
            err_sq += np.sum(err.astype(np.float64) ** 2)
            weight_sq += np.sum(ref.astype(np.float64) ** 2)
        stats[code] = count + 1, abs_max, max(rel_max, (err_sq / max(weight_sq, 1e-30)) ** 0.5)

    def matrix(name, off, m, k, code=0):
        compare_matrix(name, off, m, k, lambda i, j: hf(name, i, j), code)

    def f32(name, off, expected):
        want = np.ascontiguousarray(expected, dtype="<f4")
        region(name, off, want.nbytes)
        require(mm[off:off + want.nbytes].tobytes() == want.tobytes(), f"{name}: fp32 bytes differ")

    matrix("embed_tokens.weight", u64(72), vocab, dim)
    if head:
        require(ck.shape("lm_head.weight") == (vocab, dim), "lm_head.weight shape")
        compare_matrix("lm_head.weight", head, vocab, dim, lambda i, j: ck.read_rows_f32("lm_head.weight", i, j))
    f32("final_norm", u64(96), hf("norm.weight") + 1.0)

    for l, (typ, quant, *s) in enumerate(descs):
        p = f"layers.{l}."
        lin = types[l] == "linear_attention"
        require(typ == int(lin), p + "layer type")
        require(quant & ~0xaa == 0 and (not quant or flags2 & 4), p + "descriptor quant codes/capability")
        require(not any(s[12 if lin else 8:]), p + "unused descriptor slots")
        codes = [(quant >> (2 * i)) & 3 for i in range(4)]
        stride = row_size(dim, codes[0], scale_bytes)
        for i, norm in enumerate(("input_layernorm", "post_attention_layernorm")):
            f32(p + norm, s[i], hf(p + norm + ".weight") + 1.0)
        matrix(p + "mlp.gate_proj.weight", s[4], ff, dim, codes[2])
        matrix(p + "mlp.up_proj.weight", s[4] + ff * row_size(dim, codes[2], scale_bytes), ff, dim, codes[2])
        matrix(p + "mlp.down_proj.weight", s[5], dim, ff, codes[3])

        if lin:
            a = p + "linear_attn."
            c, z = 2 * lh * kd + lv * vd, lv * vd
            matrix(a + "in_proj_qkv.weight", s[2], c, dim, codes[0])
            matrix(a + "in_proj_z.weight", s[2] + c * stride, z, dim, codes[0])
            matrix(a + "out_proj.weight", s[3], dim, z, codes[1])
            f32(a + "conv1d.weight", s[6], hf(a + "conv1d.weight")[:, 0, :].T)
            f32(a + "A_log", s[7], -np.exp(hf(a + "A_log").astype(np.float64)))
            for i, name in enumerate(("dt_bias", "norm.weight", "in_proj_b.weight", "in_proj_a.weight"), start=8):
                f32(a + name, s[i], hf(a + name))
        else:
            a = p + "self_attn."
            q, kv = nh * hd, nkv * hd
            qg = hf(a + "q_proj.weight").reshape(nh, 1 + int(gate), hd, dim)
            qrows = qg[:, 0].reshape(q, dim)
            compare_matrix(a + "q", s[2], q, dim, lambda i, j: qrows[i:j], codes[0])
            matrix(a + "k_proj.weight", s[2] + q * stride, kv, dim, codes[0])
            matrix(a + "v_proj.weight", s[2] + (q + kv) * stride, kv, dim, codes[0])
            if gate:
                grows = qg[:, 1].reshape(q, dim)
                compare_matrix(a + "gate", s[2] + (q + 2 * kv) * stride, q, dim, lambda i, j: grows[i:j], codes[0])
            matrix(a + "o_proj.weight", s[3], dim, q, codes[1])
            for i, name in enumerate(("q_norm.weight", "k_norm.weight"), start=6):
                f32(a + name, s[i], hf(a + name) + 1.0)

    check_tokenizer(mm, u64(64), vocab, tokenizer, source / "tokenizer_config.json", region)
    regions.sort()
    for (_, a_end, a), (b_start, _, b) in zip(regions, regions[1:]):
        require(a_end <= b_start, f"{a} overlaps {b}")
    for code, (count, max_abs, max_rel) in sorted(stats.items()):
        print(f"{'Q4_0' if code else 'Q8_0'}: {count} matrices, max abs error {max_abs:.4g}, max rel Frobenius {max_rel:.4g}")
    print(f"PASS: {layers} layers, {len(regions)} file regions, {'tied' if tied else 'untied'} head, {len(mm):,} bytes")


def check_tokenizer(mm, off, vocab, tokenizer, tok_cfg, region):
    require(off % 64 == 0 and 256 <= off <= len(mm) - 64, "tokenizer header offset")
    b2t, offs, text, ht = struct.unpack_from("<4Q", mm, off)
    ht_len = (1 << 19) * 16
    require(64 <= b2t and b2t + 4 * 256 <= offs and offs + 4 * (vocab + 1) <= text <= ht <= len(mm) - off - ht_len,
            "tokenizer tables")
    region("tokenizer", off, ht + ht_len)
    require(struct.unpack_from("<I", mm, 56)[0] == (1 << 19) - 1, "tokenizer hash mask")
    offsets = np.frombuffer(mm, "<u4", count=vocab + 1, offset=off + offs)
    require(np.all(offsets[:-1] <= offsets[1:]) and offsets[-1] <= ht - text, "tokenizer byte offsets")
    doc = json.loads(tokenizer.read_text())
    vcb = doc["model"]["vocab"]
    added = {a["content"]: a["id"] for a in doc["added_tokens"]}
    special_bytes = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "user", "assistant", "\n", "\n\n")
    ids = [added[t] for t in special_bytes[:5]] + [vcb[t] for t in ("user", "assistant", "Ċ", "ĊĊ")]
    extra = json.loads(tok_cfg.read_text()).get("added_tokens_decoder", {}) if tok_cfg.exists() else {}
    sample_n = max(max(vcb.values()), max(added.values()), max(map(int, extra), default=0)) + 1
    require(struct.unpack_from("<10I", mm, 176) == (*ids, sample_n) and sample_n <= vocab, "chat ids/sampling limit")
    require(struct.unpack_from("<2I", mm, 48) == (ids[2], ids[0]), "EOS ids")
    for tid, token in zip(ids, special_bytes):
        got = bytes(mm[off + text + offsets[tid]:off + text + offsets[tid + 1]])
        require(got == token.encode("utf-8"), f"token {tid} byte string")
    stores = np.frombuffer(mm, np.dtype([("key", "<u8"), ("id", "<u4"), ("rank", "<u4")]),
                           count=1 << 19, offset=off + ht)
    merges = doc["model"]["merges"]
    ranks = range(len(merges)) if len(merges) <= 23000 else np.random.default_rng(0).choice(
        len(merges), size=23000, replace=False)
    for rank in ranks:
        merge = merges[rank]
        a, b = merge.split(" ") if isinstance(merge, str) else merge
        key = (vcb[a] << 32) | vcb[b]
        slot = ((key * 0x9e3779b97f4a7c15) & ((1 << 64) - 1)) >> 45
        for _ in range(1 << 19):
            got_key, tid, got_rank = stores[slot]
            if got_rank == 0xffffffff or int(got_key) == key:
                break
            slot = (slot + 1) & ((1 << 19) - 1)
        require(got_rank == rank and tid == vcb[a + b], f"tokenizer merge {rank}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--asmbin", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, help="override tokenizer.json in the source directory")
    args = ap.parse_args()
    ck = Checkpoint(str(args.model_dir))
    try:
        verify(args.asmbin, args.model_dir, args.tokenizer or args.model_dir / "tokenizer.json", ck)
    except (ValueError, KeyError, struct.error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        ck.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
