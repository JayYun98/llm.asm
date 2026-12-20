"""Compare complete ABI v1 replies and prefill IDs, using a CPU model stub."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_model import fixture

BEGIN, NEXT, CANCEL = range(0x1001, 0x1004)
READY, TOKEN, END, ACK, ERROR = range(0x1101, 0x1106)


def frame(kind, rid, data):
    return struct.pack("<IIQ", kind, len(data), rid) + data


def exercise(exe, model, replay):
    tx, rx, trace = bytearray(), bytearray(), bytearray()
    rid = 1 << 40
    calls = 0

    def exchange(kind, reply, data=b"", answer=b""):
        tx.extend(frame(kind, rid, data))
        rx.extend(frame(reply, rid, answer))

    def begin(prompt, ids, hit=False, limit=1, temp=0.0):
        nonlocal rid, calls
        rid += 1
        exchange(BEGIN, READY, struct.pack("<If", limit, temp) + prompt,
                 struct.pack("<II", len(ids), 0))
        calls += int(not (replay and hit))
        if limit and temp:
            trace.extend(b"I")  # sampler setup
        trace.extend(struct.pack("<Q", calls))
        trace.extend(struct.pack(f"<{len(ids)}I", *ids))
        if limit:
            trace.extend(b"PS" if temp else b"G")  # project and sample, or greedy

    begin(b"abc", [261], limit=2)
    exchange(NEXT, TOKEN, answer=b"abc")
    exchange(NEXT, TOKEN, answer=b" ")
    exchange(NEXT, END)
    begin(b"abd", [260, 100], limit=2)
    exchange(NEXT, TOKEN, answer=b"ab")
    exchange(CANCEL, ACK)
    exchange(NEXT, ERROR)
    begin(b"abd", [260, 100], hit=True, temp=0.7)
    exchange(NEXT, TOKEN, answer=b"d")
    exchange(NEXT, END)
    begin(b"abd", [260, 100], hit=True, limit=0)
    exchange(NEXT, END)
    # Cold prefill-only BEGIN must not seed or advance sampling. Its IDs
    # can be reused even after CANCEL, then a real sample must still work.
    begin(b"ab ", [260, 32], limit=0, temp=0.7)
    exchange(CANCEL, ACK)
    begin(b"ab ", [260, 32], hit=True, temp=0.7)
    exchange(NEXT, TOKEN, answer=b" ")
    exchange(NEXT, END)
    exchange(BEGIN, ERROR, bytes(8))
    begin(b"ab ", [260, 32], hit=True)
    for word in ("한", "할"):
        raw = word.encode() + b"\x00\xff"
        prompt = b"<|im_start|>" + raw + b"<|im_end|>"
        begin(prompt, [256, *raw, 257])
        begin(prompt, [256, *raw, 257], hit=True)
    full = b"abc " * 32768
    ids = [261, 32] * 32768
    begin(full, ids)
    begin(full, ids, hit=True)
    for _ in range(2):
        exchange(BEGIN, ERROR, bytes(8) + b"x" * 65537)
        calls += 1
    begin(full, ids)
    # Close stdin just after the first piece, while lookahead is outstanding.
    begin(b"abc", [261], limit=2)
    exchange(NEXT, TOKEN, answer=b"abc")
    result = subprocess.run([exe, model], input=tx, capture_output=True,
                            check=True, timeout=15)
    if result.stdout != rx:
        raise AssertionError("ABI reply mismatch")
    if result.stderr != trace:
        raise AssertionError("unexpected encoder, prefill, head or sampling trace")
    return calls


def main():
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build")
    objects = [build / name for name in ("syscalls.o", "tokenizer.o", "pretok.o")]
    if len(sys.argv) == 1:
        subprocess.check_call(["make", "-s", *objects])
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "fixture.gguf"
        fixture(model, (0, 0, 1))
        exe = Path(tmp) / "serve"
        obj = Path(tmp) / "host.o"
        for replay, ahead in ((False, False), (True, False), (False, True), (True, True)):
            flags = ["-DSERVE_REPLAY"] if replay else []
            if ahead:
                flags.append("-DABI_AHEAD")
            subprocess.check_call(["nasm", "-Werror", "-felf64", "-I./",
                                   "-I../../../../shared/", "-I../../../runtime/http-server/",
                                   *flags, "tests/serve_replay.asm", "-o", obj])
            subprocess.check_call(["ld", "-z", "noexecstack", "-o", exe, obj, *objects])
            calls = exercise(exe, model, replay)
            print(flags or "baseline", calls, "encodes; IDs and replies matched")


if __name__ == "__main__":
    main()
