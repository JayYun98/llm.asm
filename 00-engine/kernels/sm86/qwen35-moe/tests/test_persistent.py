"""Exercise persistent Q6 row strides and the final device reduction."""
from pathlib import Path
import struct
import subprocess
import tempfile
import sys
import numpy as np
from sass_emu import Kernels, Memory


class WinnerMemory(Memory):
    pending = None

    def write(self, va, data):
        if self.pending is not None:
            # One 8-byte result per selected CTA, no dense logit stores.
            assert len(data) == 8 and va in self.pending, (hex(va), len(data))
            self.pending.remove(va)
        super().write(va, data)


def rms_input(k, mem, width, x, q, scales):
    # With unit RMS and block max 1 this value rounds differently if the
    # normalized FP32 activations are quantized again instead of reused.
    src, weight = mem.alloc(width * 4), mem.alloc(width * 4)
    gamma = np.ones(width, '<f4')
    gamma[1] = 12681990 / 2**30
    mem.put(src, np.ones(width, '<f4'))
    mem.put(weight, gamma)
    args = struct.pack('<QQQIff4xQQ', src, weight, x, width, 0., 1/width, q, scales)
    k.launch('k_norm_quant256', (1,), 256, args, mem, regs=56, shmem=1024)
    assert mem.get(q, 'i1', 2)[1] == 1


def project(k, rows, width, grid, tied, selected=None, rms=False):
    mem = WinnerMemory()
    rng = np.random.default_rng(rows)
    blocks = width // 256
    base = mem.alloc(rows * blocks * 210)
    selected = range(grid) if selected is None else selected
    tiles = [i for i in range((rows + 3) // 4) if i % grid in selected]
    for tile in tiles:
        start = tile * 4
        w = rng.integers(0, 256, (min(4, rows-start), blocks, 210), dtype=np.uint8)
        w[:, :, 208:] = np.array([0.02], '<f2').view('u1')
        if tied:
            if tile == tiles[0]:
                first = w[0].copy()
            w[:] = first
        mem.put(base + start * blocks * 210, w)
    x = mem.alloc(width * 4)
    q, scales = mem.alloc(width), mem.alloc(width // 4)
    if rms:
        rms_input(k, mem, width, x, q, scales)
    else:
        mem.put(x, rng.standard_normal(width).astype('<f4'))
        k.launch('k_quant_q8_1_vec', (blocks,), 256,
                 struct.pack('<QQQI', q, scales, x, width), mem, regs=32)
    y, scratch = mem.alloc(rows * 4), mem.alloc(grid * 8)
    params = struct.pack('<QQQIIIIQ', y, base, q, rows, width, blocks * 210, 0, scales)
    k.launch('k_matvec_q6_k_q8_1', ((rows + 3) // 4,), 128, params, mem,
             regs=48, ctas=[(i, 0, 0) for i in tiles])
    mem.pending = {scratch + 8*c for c in selected}
    k.launch('k_q6_persistent', (grid,), 128,
             params + struct.pack('<QQQI', scratch, 0, 0, grid), mem,
             regs=64, shmem=1024, ctas=[(c, 0, 0) for c in selected])
    assert not mem.pending
    for c in selected:
        ids = [i for start in range(4*c, rows, 4*grid)
               for i in range(start, min(start+4, rows))]
        ref = [mem.get(y + 4*i, '<f4', 1)[0] for i in ids]
        assert np.isfinite(ref).all()
        best = int(np.argmax(ref))
        assert mem.read(scratch + c * 8, 8) == struct.pack('<fI', ref[best], ids[best])
    print('CTA winners bit-exact:', rows, width, grid, tied, list(selected))


def reduce(k):
    mem = Memory()
    scratch, out = mem.alloc(8192), mem.alloc(4)
    for count in (128, 1024):
        cases = [(idx, count - 1) for idx in range(0, count, 128)]
        for winner, other in [*cases, (count - 1, count - 1), (count - 1, 0)]:
            values = np.zeros((count, 2), dtype='<u4')
            # A higher CTA can own a lower token ID on a later sweep.
            values[:, 1] = np.arange(count)
            if winner > other:
                values[other, 1] += 4096
            values[[winner, other], 0] = 0x40000000
            mem.put(scratch, values)
            mem.put(out, np.array([0xffffffff], dtype='<u4'))
            k.launch('k_argmax_fast_p2', (1,), 128,
                     struct.pack('<QQI', scratch, out, count), mem, regs=32)
            assert mem.get(out, '<u4', 1)[0] == winner
    print('128/1024 pairs, all tiles, ties and last item passed')


def rms_trace(engine):
    # Exercise the real host's decode graph using the in-tree trace driver.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools/trace'))
    import cmp
    import synth_gguf as gguf

    def model(c, layers, mix):
        meta, tensors, _, special, tok = gguf.qwen35(c, layers, mix)
        tensors.append(('output.weight', (c['dim'], c['vocab']), gguf.Q6_K))
        tok.update({'tokenizer.ggml.eos_token_id': 4020, 'tokenizer.ggml.padding_token_id': 4021})
        return meta, tensors, 4000, special, tok

    config = dict(gguf.MODELS['qwen35-0.8b'][1], dim=2048, vocab=4096, layers=1)
    gguf.MODELS['rms-head'] = (model, config, None)
    header, size, _ = gguf.build('rms-head')
    with tempfile.TemporaryDirectory() as tmp:
        with (Path(tmp) / 'test.gguf').open('wb') as f:
            f.write(header)
            f.truncate(len(header) + size)
        subprocess.run([engine.resolve(), '--gpu', '0', '-m', 'test.gguf', '--raw', '-n', '3',
                        '--no-mtp', '--max-seq', '256', '--tokens', '-p', 'abc'],
                       cwd=tmp, stdout=subprocess.DEVNULL, check=True, timeout=30)
        launches = cmp.load(str(engine), str(Path(tmp) / 'trace.bin'), True)[0]
    heads = [i for i, (name, _, _) in enumerate(launches) if name == 'k_q6_persistent']
    assert heads
    for i in heads:
        name, _, norm = launches[i-1]
        head = launches[i][2]
        assert name == 'k_norm_quant256', name
        assert head[4:6] == norm[10:12] and head[10:12] == norm[12:14]
    print('RMS head reuses fused Q8_1 values and scales')


if __name__ == '__main__':
    path = Path(sys.argv[1])
    kernels = Kernels.from_object(path / 'kernels.o')
    for case in ((11, 256, 1, False), (17, 768, 2, True),
                 (13, 4096, 2, False), (17, 2048, 2, False), (15, 2048, 2, True), (9, 2048, 1, False)):
        project(kernels, *case)
    # The last partial grid sweep ends at CTA 639.
    project(kernels, 248320, 2048, 1024, False, (639, 640))
    project(kernels, 17, 2048, 2, False, rms=True)
    reduce(kernels)
    rms_trace(path / 'qwen35-trace')
