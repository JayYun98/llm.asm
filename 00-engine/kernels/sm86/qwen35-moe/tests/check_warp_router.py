"""Check Qwen4 ordered top-8 IDs and weights against the original CTA."""
import random
import struct
import sys

from sass_emu import Kernels, Memory


def route(kernels, scores, name, threads):
    rows = len(scores) // 256
    mem = Memory()
    src = mem.alloc(len(scores) * 4)
    mem.write(src, struct.pack(f"<{len(scores)}f", *scores))
    size = rows * 8 * 4
    ids = mem.alloc(size)
    weights = mem.alloc(size)
    args = struct.pack("<3Q2If", src, ids, weights, 256, 8, 0.73)
    kernels.launch(name, (rows,), threads, args, mem, shmem=1024, regs=32)
    return mem.read(ids, size), mem.read(weights, size)


def main():
    kernels = Kernels.from_object(sys.argv[1])
    rng = random.Random(9513)
    rows = [[0.0, -0.0] * 128, list(range(256)),
            [1000 if i % 7 == 0 else -1 for i in range(256)]]
    rows += [[rng.gauss(0, 1) for _ in range(256)] for _ in range(13)]
    for batch in (1, 2, 4, 16):
        scores = [x for row in rows[:batch] for x in row]
        expected = route(kernels, scores, "k_moe_router_topk_256", 256)
        actual = route(kernels, scores, "k_q4_moe_warp", 32)
        assert struct.unpack_from("<8I", actual[0]) == tuple(range(8))
        assert actual == expected, f"router mismatch with {batch} rows"
    print("Qwen4 warp router: ordered IDs and weights match")


if __name__ == "__main__":
    main()
