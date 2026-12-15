"""Drive the NASM slot fixture through full, sparse and refilled batches."""
import struct
import subprocess
import sys


def header(op, slot, size=0):
    return struct.pack('<III', op, slot, size)


def exercise(exe, n):
    args = [exe, '--slot-stream', '--slots', str(n), '--slot-trace']
    tx = bytearray()
    expected = [({}, 0)]
    live = {}
    last = n - 1

    def command(op, slot, prompt=b'', tokens=None):
        tx.extend(header(op, slot, len(prompt)) + prompt)
        expected.append((tokens or {}, sum(1 << i for i in live)))

    def begin(slot, prompt):
        live[slot] = prompt[0]
        command(1, slot, prompt)

    def cancel(slot):
        del live[slot]
        command(3, slot)

    def step(*waiting):
        command(2, last, tokens={i: t for i, t in live.items() if i not in waiting})

    for i in reversed(range(n)):
        begin(i, bytes([65+i]))
    step()
    step()
    cancel(0)
    cancel(last)
    step()
    begin(last, b'Z' + b'x' * 1024)
    begin(0, b'Y' + b'y' * 512)
    step(0, last)
    step(last)
    step()
    step()
    if n >= 8:
        mid = n // 2
        cancel(mid)
        begin(mid, b'M' * 1537)
        step(mid)
        cancel(mid)
        begin(mid, b'!')
        step()
        step()
    for i in range(last):
        cancel(i)
    step()
    cancel(last)
    for i in range(n):
        begin(i, bytes([97+i]) * 4080)
    for _ in range(7):
        step(*live)
    for _ in range(15):
        step()
    final = live.copy()
    live.clear()
    command(2, 0, tokens=final)
    step()

    p = subprocess.run(args, input=tx, capture_output=True, timeout=10, check=True)
    frames = iter(struct.iter_unpack('<II', p.stdout))
    for index, want in enumerate(expected):
        tokens = {}
        for slot, value in frames:
            if slot == 0xffffffff:
                assert (tokens, value) == want, (n, index, tokens, value, want)
                break
            assert slot < n and slot not in tokens
            tokens[slot] = value
        else:
            raise AssertionError((n, index, 'missing mask'))
    assert next(frames, None) is None
    trace = p.stderr.decode().splitlines()
    assert trace[1] == f'Q4_SLOTS completed slots={n:02} prefill=00 decode={n:02} chain={n:02}'
    print(trace[1], 'all IDs, masks, cancellation, refill and exact capacity passed')


def errors(exe):
    for args in [[], ['--slots', '4'], ['--slots', '8'], ['--slots', '16']]:
        n = int(args[-1]) if args else 2
        for data in (header(1, n, 1) + b'a', header(2, n), header(3, n),
                     header(1, 0, 4081) + b'a'*4081, header(1, 0, 1)):
            p = subprocess.run([exe, '--slot-stream', *args], input=data,
                               capture_output=True, timeout=3)
            assert p.returncode == 1 and p.stdout == struct.pack('<II', 0xffffffff, 0)
    for n in (0, 1, 3, 5, 15, 17, 32):
        p = subprocess.run([exe, '--slot-stream', '--slots', str(n)], input=b'',
                           capture_output=True, timeout=3)
        assert p.returncode == 1 and not p.stdout
    cmd = header(1, 15, 1) + b'a'
    p = subprocess.run([exe, '--slot-stream', '--slots', '16'], input=cmd*2,
                       capture_output=True, timeout=3)
    assert p.returncode == 1
    assert p.stdout == struct.pack('<IIII', 0xffffffff, 0, 0xffffffff, 0x8000)


if __name__ == '__main__':
    for count in (2, 4, 8, 16):
        exercise(sys.argv[1], count)
    errors(sys.argv[1])
