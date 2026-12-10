#!/usr/bin/env python3
"""Verify that eval160 delivers the input byte on frame 255."""

import argparse
import subprocess

from smoke_qemu import PROMPT, read_until


PROGRAM = b"""xor eax,eax
test r13d,1
jz draw
mov eax,0x00ff00
draw:
mov [r15],eax
xor eax,eax
jmp exit
END
"""


def check(kernel):
    cmd = [
        "qemu-system-x86_64", "-machine", "pc", "-accel", "tcg", "-cpu", "max",
        "-m", "256M", "-smp", "1", "-vga", "std", "-display", "none",
        "-monitor", "none", "-serial", "stdio", "-nic", "none", "-no-reboot",
        "-kernel", kernel,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as vm:
        pending = bytearray()
        try:
            read_until(vm.stdout, pending, PROMPT)
            for last_frame_input in (0, 1):
                tape = b"00" * 255 + f"{last_frame_input:02x}".encode()
                vm.stdin.write(b"eval160 256 0 " + tape + b"\n")
                read_until(vm.stdout, pending, b"EVAL_READY\n")
                vm.stdin.write(PROGRAM)
                out = read_until(vm.stdout, pending, PROMPT)
                result = next(line for line in out.splitlines() if line.startswith(b"EVAL_OK "))
                fields = dict(x.split(b"=") for x in result.split()[1:])
                assert fields[b"frames"] == b"256", result
                assert int(fields[b"nonbg_last"]) == last_frame_input, result
                print(result.decode(), flush=True)
            vm.stdin.write(b"halt\n")
            if vm.wait(timeout=5):
                raise RuntimeError("QEMU failed to shut down normally")
        finally:
            if vm.poll() is None:
                vm.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="build/zero-app-os.elf")
    check(parser.parse_args().kernel)
