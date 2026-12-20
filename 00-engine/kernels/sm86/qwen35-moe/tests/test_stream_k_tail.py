"""Run with python3 -B tests/test_stream_k_tail.py build/kernels.o (SM86)."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/sass-toolchain"))
import sm86_emu as emu


class DirtyCTA(emu.Cta):
    """Shared memory isn't zero-filled on CTA entry."""

    def __init__(self, *args):
        super().__init__(*args)
        self.smem[:] = b"\xff" * len(self.smem)  # NaN as FP32


def check(kernels, bits, ctas):
    # One tile, four 64-deep steps. With four CTAs each starts on a
    # single-step tail, so neither half of a previous pair was written.
    m, k, batch, padded = 64, 256, 16, 128
    mem = emu.Memory()
    stride = {4: 144, 5: 176}[bits]
    w = np.zeros((m, stride), np.uint8)
    w[:, :4] = [0, 60, 0, 60]  # FP16 d = dmin = 1
    w[:, 4:12] = 1
    w[:, 12:16] = 0x11  # scales and minima all 1, quantized values all 0
    weights = mem.put(w)
    x = mem.put(np.ones(padded * k, np.int8))
    xs = mem.put(np.tile(np.array([1, 1, 32, 32], np.float32), k // 64 * padded))
    fx = mem.zeros(max(ctas, 1) * padded * m * 4)
    y = mem.zeros(batch * m * 4)
    state = np.zeros(16, np.uint32)
    state[4], state[6] = batch, padded
    st = mem.put(state)
    p = (emu.Params().q(0x160, y).q(0x168, weights).q(0x170, x).q(0x178, 0).q(0x180, st)
         .d(0x188, m).d(0x18c, k).d(0x190, stride).d(0x194, 0).q(0x198, xs)
         .d(0x1a0, ctas).d(0x1a4, 1).q(0x1a8, fx))
    kernels.launch(f"k_gemm_kq{bits}g_imma_64x128", (ctas or 1,), 256, p.bytes(), mem,
                   shmem=0x7c00, regs=128)
    if ctas:
        q = (emu.Params().q(0x160, y).q(0x168, fx).q(0x170, st).d(0x178, m)
             .d(0x17c, k // 64).d(0x180, 1).d(0x184, ctas))
        kernels.launch("k_kq_fixup", (ctas,), 256, q.bytes(), mem, shmem=0x400)
    # All weights are -1 and activations are +1.
    actual = np.frombuffer(mem.read(y, batch * m * 4), np.float32)
    np.testing.assert_array_equal(actual, -k, err_msg=f"Q{bits}_K, {ctas} stream-K CTAs")


if __name__ == "__main__":
    kernels = emu.Kernels.from_object(sys.argv[1], emu.DENSE_MACRO_FILES)
    with patch.object(emu, "Cta", DirtyCTA):
        for bits in (4, 5):
            for ctas in (0, 2, 4):
                check(kernels, bits, ctas)
    print("Q4_K and Q5_K: whole tiles, paired and unpaired stream-K tails passed")
