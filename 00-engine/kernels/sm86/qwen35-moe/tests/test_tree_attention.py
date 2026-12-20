"""Compare assembled single-GPU tree attention with independent causal paths."""
import struct
import sys

import numpy as np

from sass_emu import Kernels, Memory


def compare(kernels, pos, dtype, parents, heads=2, kvheads=1, selected=None):
    rng = np.random.default_rng(456 + pos)
    n = len(parents)
    query = rng.normal(size=(n, heads, 256)).astype("<f4")
    gates = rng.normal(size=(n, heads, 512)).astype("<f4")
    kv = rng.normal(size=(2, pos + n, kvheads, 256)).astype(dtype)
    records = np.full((n, 16), 0x7fffffff, dtype="<u4")
    paths = []
    for node, parent in enumerate(parents):
        path = ([] if parent < 0 else paths[parent]) + [pos + node]
        paths.append(path)
        records[node, :len(path) + 1] = [len(path) - 1, *path]
    suffix = "_half" if dtype == "<f2" else ""
    group = (heads // kvheads).bit_length() - 1
    selected = selected or [(h, b) for b in range(n) for h in range(heads)]

    def launch(q, gate, planes, tree, ctas):
        mem = Memory()

        def put(data):
            addr = mem.alloc(data.nbytes)
            mem.put(addr, data)
            return addr

        output = put(np.full((len(q) + 1, heads, 256), np.nan, "<f4"))
        start = len(planes[0]) - len(q)
        state = put(np.array([0, start, len(q), 0], "<u4"))
        args = struct.pack("<6Q3If", put(q), put(planes[0]), put(planes[1]),
                           put(gate), output, state, heads, kvheads, group, 1 / 16)
        name = "k_attn_gate_256"
        if tree:
            args += struct.pack("<Q", put(records))
            name = "k_attn_q4_tree"
        kernels.launch(name + suffix, (heads, len(q)), 128, args, mem, regs=64,
                       shmem=0x1400, ctas=[(h, b, 0) for h, b in ctas])
        actual = mem.get(output, "<f4", (len(q) + 1) * heads * 256).reshape(-1, heads, 256)
        assert np.isnan(actual[-1]).all()
        return actual[:-1]

    actual = launch(query, gates, kv, True, selected)
    for h, node in selected:
        rows = [*range(pos), *paths[node]]
        expected = launch(query[node:node+1], gates[node:node+1], kv[:, rows], False, [(h, 0)])
        assert np.isfinite(expected[0, h]).all()
        assert actual[node, h].tobytes() == expected[0, h].tobytes(), (pos, h, node, dtype)

        # Also check against an oracle independent of the kernel.
        keys, values = kv[:, rows, h >> group].astype("f8")
        score = (keys @ query[node, h]) / 16
        w = np.exp(score - score.max())
        gate = gates[node, h, 256:].astype("f8")
        ref = (w @ values) / w.sum() / (1 + np.exp(-gate))
        np.testing.assert_allclose(actual[node, h], ref, atol=2e-5, rtol=5e-5)

    if pos < 32:
        # An unrelated root must not affect the last path, even with
        # non-finite KV. Poisoning an actual ancestor must be observable.
        blocked = [i for i in range(n) if pos + i not in paths[-1]]
        assert blocked
        kv[:, [pos + i for i in blocked]] = np.nan
        after = launch(query, gates, kv, True, [(0, n - 1)])
        assert after[-1, 0].tobytes() == actual[-1, 0].tobytes()
        kv[1, paths[-1][0]] = 100
        changed = launch(query, gates, kv, True, [(0, n - 1)])
        assert changed[-1, 0].tobytes() != actual[-1, 0].tobytes()
    print(pos, dtype, "tree nodes", n, "GQA", heads, kvheads, "CTAs", len(selected),
          "bit-identical to separate causal paths", flush=True)


if __name__ == "__main__":
    k = Kernels.from_object(sys.argv[1])
    for precision in ("<f2", "<f4"):
        compare(k, 1, precision, [-1, -1, 0, 1, 0, 4, 3])
        compare(k, 7, precision, [-1, -1, *range(1, 14)], 1)
    compare(k, 511, "<f2", [-1, 0, 0, 2], 16, 2, [(15, 3)])
