"""Compare the assembled two-row Q6_K head against two single-row launches."""
import struct
import sys
from pathlib import Path

import numpy as np

from sass_emu import Kernels, Memory


def check(kernels, width):
    rng = np.random.default_rng(width)
    rows = 7
    stride = width // 256 * 210
    weights = rng.integers(256, size=(rows, width // 256, 210), dtype=np.uint8)
    scales = rng.uniform(-0.1, 0.1, weights.shape[:2]).astype('<f2')
    weights[:, :, 208:] = scales.view('u1').reshape(rows, -1, 2)
    inputs = rng.standard_normal((2, width)).astype('<f4')
    mem = Memory()
    w = mem.alloc(weights.nbytes)
    mem.put(w, weights)
    x = mem.alloc(inputs.nbytes)
    mem.put(x, inputs)

    def project(first, count, name):
        q = mem.alloc(count * width)
        scales = mem.alloc(count * width // 4)
        out = mem.alloc(count * rows * 4)
        mem.put(out, np.full(count * rows, np.nan, dtype='<f4'))
        quant = struct.pack('<QQQI', q, scales, x + first * width * 4, count * width)
        kernels.launch('k_quant_q8_1_vec', (count * width // 256,), 256, quant, mem, regs=32)
        params = struct.pack('<QQQIIIIQ', out, w, q, rows, width, stride, 0, scales)
        kernels.launch(name, ((rows + 3) // 4,), 128, params, mem, regs=56)
        return mem.get(out, '<f4', count * rows)

    ref = np.stack([project(i, 1, 'k_matvec_q6_k_q8_1') for i in range(2)])
    assert np.isfinite(ref).all() and not np.array_equal(ref[0], ref[1])
    pair = project(0, 2, 'k_gemm_q6_k_q8_1_b2').reshape(ref.shape)
    np.testing.assert_array_equal(pair.view('<u4'), ref.view('<u4'))
    print(f'Q6_K K={width}: both rows bit-identical')


if __name__ == '__main__':
    build = Path(sys.argv[1])
    kernels = Kernels(build / 'sm86.dis', build / 'syms')
    for width in (256, 768, 2048):
        check(kernels, width)
