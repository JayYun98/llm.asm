#!/usr/bin/env python3
"""Exercise the hybrid Linux CLI with a two-layer sparse Q2_0 fixture."""
import argparse
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from export_weights import bytes_to_unicode, pack_tokenizer_blob


D, VOCAB = 1024, 151670
ROW = 18 * (D // 64)
A, B, PAD = 65, 66, 67


def fixture(path):
    # Q2_0 rows use a half scale and 16 code bytes per 64 consecutive values.
    def constant_row(scale, code_byte):
        return (struct.pack("<e", scale) + bytes([code_byte]) * 16) * (D // 64)

    raw_tokens = [bytes([b]) for b in range(256)] + [b""] * (VOCAB - 256)
    b2u = bytes_to_unicode()
    tok = pack_tokenizer_blob({b2u[b]: b for b in range(256)}, [], raw_tokens)
    # Positions 0 and 1 pass through GDN (Hk=4, Hv=8) and full attention.
    # Zero projections leave only the residual. A constant rotated embedding
    # restores to -32*e0, so the signed Hadamard of the normalized residual
    # is almost exactly the all-ones vector.
    dims = (
        (4*D, 4*D, 3*D*ROW, D*ROW, 2*D*ROW, D*ROW,
         4*4*2*D, 4*8, 4*8, 4*128, 4*D*8, 4*D*8),
        (4*D, 4*D, (2*D + 2*2*128)*ROW, D*ROW, 2*D*ROW, D*ROW, 4*128, 4*128),
    )
    with path.open("w+b") as f:
        def section(n, payload=b""):
            off = (f.tell() + 63) & -64
            f.seek(off)
            f.write(payload)
            f.seek(off + n)
            return off

        table = section(256 + 2*136) + 256
        tokens = section(len(tok), tok)
        signs = section(3*D, b"\xff" + b"\x01" * (3*D - 1))
        embed = section(VOCAB*ROW)
        descs = [[section(size) for size in slots] for slots in dims]
        norm = section(4*D, struct.pack("<f", 1.0) * D)
        head = section(VOCAB*ROW)
        size = f.tell()
        f.truncate(size)  # zero matrices and unused rows remain sparse
        f.seek(embed + A*ROW)
        f.write(constant_row(1.0, 0xaa) * 2)
        f.seek(head + A*ROW)
        f.write(constant_row(1/32, 0x00) + constant_row(1/32, 0xaa) + constant_row(1/16, 0xaa))
        f.seek(table)
        for typ, slots in zip((1, 0), descs):
            f.write(struct.pack("<II16Q", typ, 0, *slots, *([0] * (16 - len(slots)))))
        f.seek(0)
        f.write(struct.pack("<4s9I2f4I6Q16xQQ8I10I2Q24x",
                            b"ASML", 3, D, D, 2, 8, 2, 128, VOCAB, 16, 1e-6, 1e7,
                            1, 2, 0x7ffff, 6, tokens, embed, descs[0][0], 0, norm, size,
                            table, 1, 4, 8, 128, 128, 4, 32, 0x0b, 0,
                            1, 2, 3, 4, 5, 6, 7, 8, 9, PAD, head, signs))
    return signs


def run(engine, model, *args):
    return subprocess.run([engine, "-m", model, "-c", "16", "-n", "1", "-t", "1", "--print-tokens", *args],
                          capture_output=True, timeout=120)


def refused(result, reason):
    assert result.returncode > 0 and reason in result.stderr, result.stderr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine")
    p.add_argument("--legacy-engine")
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        model = Path(tmp) / "ternary.asmbin"
        signs = fixture(model)
        logits = Path(tmp) / "logits"
        got = run(args.engine, model, "--tokens", "65,66", "--dump-logits", logits)
        assert (got.returncode == 0 and b"GEN_TOKENS:66\n" in got.stderr and got.stdout == b"B\n"), got
        a, b, pad = struct.unpack_from("<3f", logits.read_bytes(), A*4)
        assert all(math.isclose(x, y, abs_tol=0.005) for x, y in zip((a, b, pad), (-32, 32, 64))), (a, b, pad)
        if args.legacy_engine:
            refused(run(args.legacy_engine, model, "--tokens", "65"), b"failed to load .asmbin model")
        with model.open("r+b") as f:
            for off, value, reason in ((signs, b"\0", b"sign section"),
                                       (168, b"\x0f", b"cannot set EXT_QUANT"),
                                       (136, b"\0", b"layer descriptor type")):
                f.seek(off)
                old = f.read(1)
                f.seek(off)
                f.write(value)
                f.flush()
                refused(run(args.engine, model, "--tokens", "65"), reason)
                f.seek(off)
                f.write(old)
                f.flush()
    print("PASS hybrid GDN/attention raw CLI, analytical logits, pad excluded, bad signs/flags/mask rejected")


if __name__ == "__main__":
    main()
