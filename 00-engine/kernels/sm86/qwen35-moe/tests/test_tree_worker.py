"""Check the Qwen4 worker with an integer fixture or one resident GPU model."""
import argparse
import random
import struct
import subprocess


def frame(op, ids, parents=()):
    return struct.pack(f"<II{len(ids)}I{len(parents)}i", op, len(ids), *ids, *parents)


def exchange(proc, op, ids, parents=()):
    proc.stdin.write(frame(op, ids, parents))
    proc.stdin.flush()
    n = {1: 1, 6: 2}.get(op, len(ids))
    return list(struct.unpack(f"<{n}I", proc.stdout.read(4 * n)))


def recurrence(ids):
    acc = total = 0
    scores = []
    for i, token in enumerate(ids, 1):
        acc += token
        total += acc
        scores.append((2 * acc + total + i) & 255)
    return scores


def stress(proc):
    rng = random.Random(934)
    for case in range(450):
        n = case % 15 + 1
        prompt = rng.choices(range(256), k=65 if case < 15 else 3)
        ids = rng.choices(range(256), k=n)
        parents = [rng.randrange(-1, i) for i in range(n)]
        if case < 15:
            parents = list(range(-1, n - 1))
        paths = []
        for token, parent in zip(ids, parents):
            paths.append(([] if parent < 0 else paths[parent]) + [token])
        assert exchange(proc, 1, prompt) == recurrence(prompt)[-1:]
        expected = [recurrence(prompt + path)[-1] for path in paths]
        for _ in range(2):
            assert exchange(proc, 5, ids, parents) == expected, case
        commit = rng.choice(paths)
        assert exchange(proc, 3, commit) == recurrence(prompt + commit)[-len(commit):]
        if len(prompt) + len(commit) <= 78:
            assert exchange(proc, 2, [33, 4]) == recurrence(prompt + commit + [33, 4])[-2:]
    print("450 trees: repeat, commit and rollback against independent paths")
    prompt = list(range(16))
    root, = exchange(proc, 1, prompt)
    winners = exchange(proc, 4, [root] + [0] * 63)
    actual = [root] + winners[:-1]
    assert winners == recurrence(prompt + actual)[16:]
    assert exchange(proc, 3, actual) == winners
    assert exchange(proc, 1, prompt) == [root]
    assert exchange(proc, 4, [root, 0]) == winners[:2]
    assert exchange(proc, 3, [root, 0]) == recurrence(prompt + [root, 0])[-2:]
    print("64-step greedy probe, exact capacity and divergent commit passed")


def malformed(binary):
    begin = frame(1, [2])
    for tail in [frame(5, [8], [0]), frame(5, [8], [-2]), frame(5, [8, 9], [-1, 2]),
                 frame(5, [8]), frame(5, []), frame(5, [9]*16, [-1]*16),
                 frame(2, [256]), frame(3, [4]*65), frame(4, [1])[:-1],
                 frame(7, [1]), frame(1, [0]*81), b"\x05"]:
        p = subprocess.run([binary], input=begin + tail, capture_output=True, timeout=5)
        assert p.returncode == 23 and len(p.stdout) == 4, (tail, p)
    p = subprocess.run([binary], input=frame(2, [1]), capture_output=True, timeout=5)
    assert p.returncode == 23 and not p.stdout
    data = frame(1, [1]*66) + frame(5, [2]*15, [-1]*15)
    p = subprocess.run([binary], input=data, capture_output=True, timeout=5)
    assert p.returncode == 23 and len(p.stdout) == 4
    print("Malformed trees, frames, token IDs and capacity errors rejected")


def worker_modes(binary):
    for option in (["--serve-abi"], ["--inspect"], ["--chat"], ["-p", "text"],
                   ["--temp", "1"], ["--input-ids", "file"], ["--tokens"]):
        for flags in (["--tree-worker", *option], [*option, "--tree-worker"]):
            p = subprocess.run([binary, "-m", "missing", *flags], capture_output=True, timeout=5)
            assert p.returncode == 1 and not p.stdout and b"--tree-worker" in p.stderr, flags
    print("Conflicting CLI modes rejected before loading weights")


def smoke(proc, prompt):
    root, = exchange(proc, 1, prompt)
    ref = [root] + exchange(proc, 4, [root] + [0] * 8)
    assert exchange(proc, 1, prompt) == [root]
    # Insert a sibling between the winning parent and its child.
    for i in (0, 3, 6):
        a, b, c, bonus = ref[i:i+4]
        other = int(b == 0)
        scores = exchange(proc, 5, [a, other, b, c], [-1, 0, 0, 2])
        assert [scores[0], scores[2], scores[3]] == [b, c, bonus], (i, scores, ref)
        assert exchange(proc, 2, [a, other]) == [b, scores[1]]
        assert exchange(proc, 6, [a, other, c]) == [1, b]
        assert exchange(proc, 6, [a, b, c]) == [3, bonus]
        assert exchange(proc, 3, [a, b, c]) == [b, c, bonus]
    print("3 packed probes, sibling checks and early confirmation matched greedy:", ref)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--engine")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--model")
    parser.add_argument("--ple")
    args = parser.parse_args()
    command = [args.binary]
    prompt = [1, 2, 0]
    if args.gpu is not None:
        if not args.model or not args.ple:
            parser.error("--gpu requires --model and --ple")
        command += ["--tree-worker", "--gpu", str(args.gpu), "-m", args.model,
                    "--ple-gguf", args.ple, "--kv-fp16", "--max-seq", "512"]
        prompt = [248045, 846, 198, 657, 279, 6511, 314, 9338,
                  13, 248046, 198, 248045, 74455, 198, 248068, 198]
    else:
        malformed(args.binary)
        if args.engine:
            worker_modes(args.engine)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if args.gpu is None:
            stress(proc)
        smoke(proc, prompt)
        proc.stdin.close()
        assert not proc.stdout.read() and proc.wait() == 0
