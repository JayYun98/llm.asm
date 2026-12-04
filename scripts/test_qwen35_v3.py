#!/usr/bin/env python3
"""Synthetic v3 export, exact Q4/Q8 dispatch parity and native loader tests."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from make_synth_hf import make_tokenizer, VOCAB_SIZE
from qwen35.wire import row_size, unpack_rows

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "scripts/export_weights.py"
VERIFY = ROOT / "scripts/verify_export_qwen35.py"
DIM, FF, HEADS, HD = 64, 192, 2, 32


def build_checkpoint(path, tied, dim=DIM, sparse=True):
    path.mkdir(exist_ok=True)
    cfg = dict(model_type="qwen3_5_text", hidden_size=dim, intermediate_size=FF, num_hidden_layers=2,
               num_attention_heads=HEADS, num_key_value_heads=1, head_dim=HD, vocab_size=VOCAB_SIZE,
               layer_types=["full_attention", "linear_attention"], rms_norm_eps=1e-6,
               rope_parameters={"rope_theta": 1e7, "partial_rotary_factor": 0.5},
               attn_output_gate=True, linear_num_key_heads=1, linear_num_value_heads=1,
               linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4)
    (path / "config.json").write_text(json.dumps(dict(text_config=cfg, tie_word_embeddings=tied)))
    (path / "tokenizer.json").write_text(json.dumps(make_tokenizer()))

    def projection(m, k, seed):
        if not sparse:
            return np.random.default_rng(seed).normal(0, 0.125, (m, k)).astype("<f4")
        # One nonzero per row makes the Q4 and its equivalent Q8 dot bit-exact
        # even though their AVX2 kernels reduce blocks in different orders.
        r = np.arange(m)
        w = np.zeros((m, k), dtype="<f4")
        w[r, (11 * r + seed) % k] = (4 + (r + seed) % 5) * (1 - 2 * ((r + seed) % 2)) / 16
        return w

    emb = np.zeros((VOCAB_SIZE, dim), dtype="<f4")
    emb[:256] = (np.random.default_rng(91).integers(-15, 16, (256, dim)) / 64).astype("<f4")
    w = {"embed_tokens.weight": emb, "norm.weight": np.arange(dim, dtype="<f4") / 512}
    for l in range(2):
        p = f"layers.{l}."
        w[p + "input_layernorm.weight"] = np.arange(dim, dtype="<f4") / 1024
        w[p + "post_attention_layernorm.weight"] = -w[p + "input_layernorm.weight"]
        for i, (n, m, k) in enumerate((("gate", FF, dim), ("up", FF, dim), ("down", dim, FF))):
            w[p + f"mlp.{n}_proj.weight"] = projection(m, k, 3 * i + l + 1)
        if l == 0:
            a = p + "self_attn."
            for i, (n, m, k) in enumerate((("q", 2 * HEADS * HD, dim), ("k", HD, dim),
                                           ("v", HD, dim), ("o", dim, HEADS * HD))):
                w[a + f"{n}_proj.weight"] = projection(m, k, 3 * i + 2)
            for n in ("q", "k"):
                w[a + f"{n}_norm.weight"] = np.zeros(HD, dtype="<f4")
        else:
            a = p + "linear_attn."
            for i, (n, m, k) in enumerate((("in_proj_qkv", 384, dim), ("in_proj_z", 128, dim),
                                           ("out_proj", dim, 128), ("in_proj_b", 1, dim), ("in_proj_a", 1, dim))):
                w[a + n + ".weight"] = projection(m, k, 5 * i + 2)
            w[a + "conv1d.weight"] = np.tile(np.array([1, -2, 3, 8], dtype="<f4") / 8, (384, 1, 1))
            w[a + "A_log"] = np.array([-0.5], dtype="<f4")
            w[a + "dt_bias"] = np.array([-0.25], dtype="<f4")
            w[a + "norm.weight"] = np.ones(128, dtype="<f4")

    w = {"model.language_model." + name: tensor for name, tensor in w.items()}
    if not tied:
        w["lm_head.weight"] = np.zeros_like(emb)
        w["lm_head.weight"][:256] = np.roll(emb[:256], 13, axis=1) * -0.5
    hdr, extent = {}, 0
    for name, tensor in w.items():
        hdr[name] = dict(dtype="F32", shape=tensor.shape, data_offsets=[extent, extent + tensor.nbytes])
        extent += tensor.nbytes
    with (path / "model.safetensors").open("wb") as f:
        header = json.dumps(hdr).encode()
        header += b" " * (-len(header) % 8)
        f.write(struct.pack("<Q", len(header)) + header)
        for tensor in w.values():
            f.write(tensor.tobytes())


def get(data, off, fmt="I"):
    return struct.unpack_from("<" + fmt, data, off)[0]


def put(data, off, val, fmt="I"):
    struct.pack_into("<" + fmt, data, off, val)


def run(cmd, error=None):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=60)
    if error is None:
        if r.returncode != 0:
            raise AssertionError(f"{shlex.join(map(str, cmd))}: exit {r.returncode}\n"
                                 + r.stderr.decode(errors="replace"))
    elif not (r.returncode == 2 and error.encode() in r.stderr and b"Traceback" not in r.stderr):
        raise AssertionError(f"{shlex.join(map(str, cmd))}: expected {error!r}, got exit {r.returncode}, {r.stderr!r}")
    return r.stdout


def export(src, dst, *flags, exporter=EXPORT, error=None):
    out = run([sys.executable, exporter, "--model-dir", src, "--out", dst, "--max-seq-len", "8", *flags], error)
    if error:
        assert not dst.exists(), f"{dst} should not have been written"
    return out


def descriptor(data, layer):
    return get(data, 128, "Q") + 136 * layer


def slot_pos(data, layer, slot):
    return descriptor(data, layer) + 8 + 8 * slot


def matrix_shape(data, layer, slot):
    dim, ff = (get(data, i) for i in (8, 12))
    if slot == 4:
        return 2 * ff, dim
    if slot == 5:
        return dim, ff
    if get(data, descriptor(data, layer)) == 1:
        kh, vh, kd, vd = (get(data, i) for i in (144, 148, 152, 156))
        return (2 * (kh * kd + vh * vd), dim) if slot == 2 else (dim, vh * vd)
    nh, nkv, hd = (get(data, i) for i in (20, 24, 28))
    rows = (nh * (1 + bool(get(data, 168) & 1)) + 2 * nkv) * hd
    return (rows, dim) if slot == 2 else (dim, nh * hd)


def matrix_bytes(data, layer, slot):
    m, k = matrix_shape(data, layer, slot)
    off = get(data, slot_pos(data, layer, slot), "Q")
    code = (get(data, descriptor(data, layer) + 4) >> (2 * (slot - 2))) & 3
    return bytes(data[off:off + m * row_size(k, code, 2)]), k


def append_matrix(data, layer, slot, raw):
    data.extend(b"\0" * (-len(data) % 64))
    put(data, slot_pos(data, layer, slot), len(data), "Q")
    data.extend(raw)
    put(data, 104, len(data), "Q")


def equivalent_q8(source, dest, keep=(0, 0)):
    data = bytearray(source.read_bytes())
    for l, retain in enumerate(keep):
        desc = descriptor(data, l)
        quant = get(data, desc + 4)
        for slot in range(2, 6):
            bit = 2 << (2 * (slot - 2))
            if quant & bit and not retain & bit:
                raw, k = matrix_bytes(data, l, slot)
                codes, scales = unpack_rows(raw, k, 2, 2)
                # Q8 uses nonnegative scales. Fold any Q4 scale sign into the
                # integer codes without changing a single dequantized weight.
                signed = (codes * np.where(scales[..., None] < 0, -1, 1)).astype(np.int8).reshape(-1, k)
                q8 = np.concatenate([signed.view(np.uint8),
                                     np.abs(scales).astype("<f2").view(np.uint8)], axis=1)
                append_matrix(data, l, slot, q8.tobytes())
        put(data, desc + 4, quant & retain)
    if not any(keep) and get(data, 216, "Q") == 0:
        put(data, 168, get(data, 168) & ~4)
    dest.write_bytes(data)


def check_equivalent(source, other, quant_words):
    a, b = source.read_bytes(), other.read_bytes()
    for l, word in enumerate(quant_words):
        assert get(b, descriptor(b, l) + 4) == word
        for slot in range(2, 6):
            decoded = []
            for model in (a, b):
                raw, k = matrix_bytes(model, l, slot)
                code = (get(model, descriptor(model, l) + 4) >> (2 * (slot - 2))) & 3
                q, d = unpack_rows(raw, k, code, 2)
                decoded.append(q * d.astype(np.float32)[..., None])
            assert np.array_equal(*decoded), f"{other}: L{l} slot {slot} changed weight values"


def wire_check(path, quant, untied, fp16=True):
    with path.open("rb") as f:
        h = f.read(256 + 2 * 136)
    assert get(h, 4) == 3 and get(h, 168) == (3 | (4 if quant or untied else 0)), path
    assert get(h, 60) == (2 | int(not untied) | (4 if fp16 else 0)), path
    assert bool(get(h, 216, "Q")) == untied and not any(h[112:128] + h[224:256]), path
    assert [get(h, descriptor(h, l) + 4) for l in range(2)] == [quant, quant], path


def python_checks(work, base_exporter):
    tied, untied, narrow = work / "tied", work / "untied", work / "narrow"
    build_checkpoint(tied, True)
    build_checkpoint(untied, False)
    build_checkpoint(narrow, True, dim=32, sparse=False)
    legacy, mixed, all_q4, head_only, narrow_q4 = (
        work / f"{kind}.asmbin" for kind in ("legacy-q8", "mixed", "all-q4-untied", "q8-untied", "narrow-q4"))
    for src, dst, quant, head, flags in [
        (tied, legacy, 0, False, ()),
        (tied, mixed, 0x82, False, ("--quant", "q4_0", "--keep-q8", "o,gate_up", "--q4-search", "none")),
        (untied, all_q4, 0xaa, True, ("--quant", "q4_0")),
        (untied, head_only, 0, True, ()),
        (narrow, narrow_q4, 0x88, False, ("--quant", "q4_0", "--keep-q8", "qkv,gate_up")),
    ]:
        export(src, dst, *flags)
        wire_check(dst, quant, head)
        print(f"{dst.name}: {run([sys.executable, VERIFY, '--model-dir', src, '--asmbin', dst]).decode().strip()}")
    keep_all = work / "keep-all.asmbin"
    export(tied, keep_all, "--quant", "q4_0", "--q8-keep", "qkv,o,gate_up,down")
    assert keep_all.read_bytes() == legacy.read_bytes(), "keeping every slot Q8 must write plain v3"
    if base_exporter:
        old = work / "base.asmbin"
        export(tied, old, exporter=base_exporter)
        assert old.read_bytes() == legacy.read_bytes(), "legacy v3 differs from base exporter"
        print("Legacy v3 byte comparison against base: PASS")

    fp32 = work / "legacy-q8-fp32.asmbin"
    export(tied, fp32, "--scale-dtype", "fp32")
    wire_check(fp32, 0, False, fp16=False)
    print(f"{fp32.name}: {run([sys.executable, VERIFY, '--model-dir', tied, '--asmbin', fp32]).decode().strip()}")

    absent = work / "rejected.asmbin"
    export(tied, absent, "--quant", "q4_k", error="supports only Q8_0 and Q4_0")
    export(tied, absent, "--embed-quant", "q4_0", error="embedding and LM head must be Q8_0")
    export(tied, absent, "--quant", "q4_0", "--scale-dtype", "fp32", error="requires --scale-dtype fp16")
    export(tied, absent, "--quant", "q4_0", "--keep-q8", "bad", error="unknown --q8-keep group")
    export(narrow, absent, "--quant", "q4_0", error="Q4_0 group qkv: K=32")
    cfg_path = tied / "config.json"
    config = cfg_path.read_text()
    try:
        cfg_path.write_text(json.dumps(dict(json.loads(config), tie_word_embeddings=False)))
        export(tied, absent, error="checkpoint has no lm_head.weight")
        bad_rope = json.loads(config)
        bad_rope["text_config"]["rope_parameters"]["partial_rotary_factor"] = 0.25  # rot_dim=8
        cfg_path.write_text(json.dumps(bad_rope))
        export(tied, absent, "--quant", "q4_0", error="rot_dim=8 must be 0 or a multiple of 16")
    finally:
        cfg_path.write_text(config)
    print("Exporter refusal cases: 7 PASS")

    split, exact = work / "different-layer-quants.asmbin", work / "equivalent-q8.asmbin"
    equivalent_q8(all_q4, split, (0x82, 0x28))
    equivalent_q8(all_q4, exact)
    check_equivalent(all_q4, split, (0x82, 0x28))
    check_equivalent(all_q4, exact, (0, 0))
    print("Independent decoding: 8 projection slots agree exactly in Q4, mixed and Q8 fixtures: PASS")
    return legacy, mixed, all_q4, head_only, narrow_q4, split, exact, fp32


def build_native(work, fast):
    flags = ["-f", "elf64", "-Ishared/", "-DQWEN35=1", f"-DFAST_Q8={fast}"]
    objs = []
    for src in ["scripts/qwen35/fixture_runner.asm"] + [
        f"shared/{x}.asm" for x in ("syscalls", "math", "matmul", "threads", "transformer")
    ]:
        obj = work / f"{Path(src).stem}-{fast}.o"
        run([os.environ.get("NASM", "nasm"), *flags, src, "-o", obj])
        objs.append(obj)
    exe = work / f"qwen35-fixture-fast{fast}"
    ld = os.environ.get("LD") or shutil.which("x86_64-linux-gnu-ld") or "ld"
    run([ld, "-m", "elf_x86_64", "-static", "-z", "noexecstack", "-o", exe, *objs])
    return exe


def native_checks(work, runner, models):
    legacy, mixed, all_q4, head_only, narrow, split, exact, fp32 = models
    fast, slow = (runner + [build_native(work, f)] for f in (1, 0))

    def forward(cmd, model):
        out = run(cmd + [model])
        with model.open("rb") as f:
            dim = get(f.read(32), 8)
        vec = np.frombuffer(out, dtype="<f4").reshape(3, 4 * dim + 256)
        assert np.isfinite(vec).all(), f"{model}: non-finite output"
        for i in (0, 1):
            assert np.any(vec[:, i * dim:(i + 1) * dim] != vec[:, (i + 1) * dim:(i + 2) * dim]), (
                f"{model}: layer {i} tap did not change the residual")
        assert np.any(vec[:, -256:] != 0), f"{model}: all logits are zero"
        return out

    tied_lo = forward(fast, legacy)
    forward(fast, fp32)
    forward(fast, mixed)
    forward(fast, narrow)
    untied_lo = forward(fast, head_only)
    # Legacy and untied-Q8 have identical layers and different heads.
    tied_out, untied_out = [np.frombuffer(b, "<f4").reshape(3, -1) for b in (tied_lo, untied_lo)]
    assert np.array_equal(tied_out[:, :-256], untied_out[:, :-256])
    assert np.any(tied_out[:, -256:] != untied_out[:, -256:])
    want = forward(fast, exact)
    for model in (all_q4, split):
        got = forward(fast, model)
        assert want == got, f"{model}: Q4 and equivalent Q8 differ (first byte " + str(
            next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), None)) + ")"
    print("Native FAST_Q8=1: legacy/mixed/narrow/untied forward; exact taps and logits for both layer types: PASS")
    forward(slow, legacy)
    forward(slow, head_only)
    run(slow + [all_q4], "v3 Q4_0 slots require FAST_Q8=1")
    print("Native FAST_Q8=0: legacy and untied Q8 forward; Q4 rejected: PASS")

    tmp = work / "range-case.asmbin"
    source = all_q4.read_bytes()
    for layer in range(2):
        for slot in range(2, 6):
            b = bytearray(source)
            raw, _ = matrix_bytes(b, layer, slot)
            append_matrix(b, layer, slot, raw)
            tmp.write_bytes(b)
            assert forward(fast, tmp) == want, f"L{layer} slot {slot} exact-extent case"
            put(b, 104, len(b) - 1, "Q")
            tmp.write_bytes(b)
            run(fast + [tmp], "a layer tensor in the descriptor table lies outside the file")
            put(b, 104, len(b), "Q")
            b[-len(raw):] = bytes(len(raw))  # zero FP16 scales make the projection zero
            tmp.write_bytes(b)
            assert run(fast + [tmp]) != want, f"L{layer} slot {slot} does not affect the forward output"

    cases = [
        (all_q4, 168, 15, "I", "unknown bits in flags"),
        (mixed, 168, 3, "I", "invalid v3 descriptor quant codes or missing"),
        (all_q4, descriptor(source, 0) + 4, 0xa6, "I", "invalid v3 descriptor quant codes"),  # code 1 in slot 3
        (all_q4, descriptor(source, 1) + 4, 0xea, "I", "invalid v3 descriptor quant codes"),  # code 3 in slot 5
        (all_q4, descriptor(source, 1) + 4, 0x1aa, "I", "invalid v3 descriptor quant codes"),  # reserved
        (all_q4, 60, 2, "I", "Q4_0 slots require fp16"),
        (mixed, 8, 32, "I", "Q4_0 slot K must be a multiple of 64"),  # slot 2
        (all_q4, 20, 1, "I", "Q4_0 slot K must be a multiple of 64"),  # slot 3 full, K=32
        (all_q4, 8, 32, "I", "Q4_0 slot K must be a multiple of 64"),  # slot 4
        (all_q4, 12, 160, "I", "Q4_0 slot K must be a multiple of 64"),  # slot 5
        (all_q4, slot_pos(source, 0, 2), get(source, slot_pos(source, 0, 2), "Q") + 1, "Q", "a layer tensor"),
        (all_q4, slot_pos(source, 1, 3), 192, "Q", "a layer tensor"),
        (all_q4, slot_pos(source, 1, 5), (1 << 64) - 64, "Q", "a layer tensor"),
        (all_q4, slot_pos(source, 1, 10), 0, "Q", "a layer tensor"),
        (head_only, 168, 3, "I", "v3 lm_head offset requires"),
        (head_only, 60, 7, "I", "sets both tied embeddings"),
        (head_only, 216, 0, "Q", "neither tied embeddings nor an lm_head"),
        (head_only, 216, 192, "Q", "lm_head offset"),
        (head_only, 216, get(source, 216, "Q") + 1, "Q", "lm_head offset"),
        (head_only, 216, head_only.stat().st_size - 64, "Q", "a tensor in the model header lies outside the file"),
    ]
    for model, off, value, typ, err in cases:
        b = bytearray(model.read_bytes())
        put(b, off, value, typ)
        tmp.write_bytes(b)
        run(fast + [tmp], err)
    tmp.unlink()
    print(f"Native loader: 8 exact extents, 8 short extents, {len(cases)} malformed headers/descriptors: PASS")
    print("Native fixture: zeroing any projection changes the forward output (8 checks): PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, help="write fixtures here (default: temporary directory)")
    ap.add_argument("--base-exporter", type=Path, help="also compare legacy bytes with this exporter")
    ap.add_argument("--native", action="store_true", help="build and run the x86-64 Linux NASM test entry point")
    ap.add_argument("--runner", default="", help="prefix for --native, e.g. 'qemu-x86_64 -cpu max'")
    args = ap.parse_args()

    def check(work):
        work = work.resolve()
        work.mkdir(parents=True, exist_ok=True)
        models = python_checks(work, args.base_exporter)
        if args.native:
            native_checks(work, shlex.split(args.runner), models)

    if args.work:
        check(args.work)
    else:
        with TemporaryDirectory(prefix="qwen35-v3-") as tmp:
            check(Path(tmp))


if __name__ == "__main__":
    main()
