import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

repo = pathlib.Path(__file__).resolve().parents[1]
tool = repo / 'tools/tlog2txt.py'

class TestTokenLogCLI(unittest.TestCase):
    def test_empty_dump(self):
        with tempfile.TemporaryDirectory() as directory:
            files = pathlib.Path(directory)
            model = files / 'one-token.asmbin'
            header = bytearray(128)
            struct.pack_into('<4sI', header, 0, b'ASML', 2)
            struct.pack_into('<I', header, 32, 1)
            struct.pack_into('<Q', header, 64, len(header))
            tokenizer = struct.pack('<QQQQ', 64, 64, 72, 73) + bytes(32)
            model.write_bytes(header + tokenizer + struct.pack('<II', 0, 1) + b'A')
            def run(log, stdin=None):
                return subprocess.run([sys.executable, str(tool), str(model), str(log), '--raw'],
                                      input=stdin, capture_output=True)
            dump = files / 'dump.txt'
            dump.write_bytes(b'\n')
            inputs = [(dump, None, b''), ('-', b'\n', b''),
                      ('-', b'0,0\n', b'AA'),
                      ('-', struct.pack('<4sIII', b'TLG1', 1, 0, 0), b'')]
            for log, stdin, expected in inputs:
                with self.subTest(log=log, stdin=stdin):
                    p = run(log, stdin)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertEqual(p.stdout, expected)
            bad = run('-', b'not a log\n')
            self.assertNotEqual(bad.returncode, 0)

    def test_tokenizer_sections_do_not_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            model = pathlib.Path(directory) / "model.asmbin"
            header = bytearray(128)
            struct.pack_into("<4sI", header, 0, b"ASML", 2)
            struct.pack_into("<I", header, 32, 2)
            struct.pack_into("<Q", header, 64, len(header))

            # Real section order: byte-to-token table, offsets, token bytes,
            # merge table (only a small sentinel is needed for this reader).
            offsets, pieces, merges = 1088, 1152, 1156
            blob = bytearray(merges + 8)
            struct.pack_into("<QQQQ", blob, 0, 64, offsets, pieces, merges)
            struct.pack_into("<III", blob, offsets, 0, 2, 4)
            blob[pieces:merges] = b"ABCD"
            blob[merges:] = b"HASHDATA"

            def run(data):
                model.write_bytes(header + data)
                return subprocess.run([sys.executable, str(tool), str(model), "-", "--raw"],
                                      input=b"0,1\n", capture_output=True)

            valid = run(blob)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(valid.stdout, b"ABCD")

            for label, position, fmt, value in (
                ("token bytes cross into merges", offsets + 8, "<I", 8),
                ("nonzero first token offset", offsets, "<I", 1),
                ("offset table overlaps token bytes", 16, "<Q", offsets + 8),
                ("merge offset outside file", 24, "<Q", len(blob) + 1),
                ("token bytes follow merge table", 24, "<Q", pieces - 1),
            ):
                with self.subTest(label=label):
                    corrupt = bytearray(blob)
                    struct.pack_into(fmt, corrupt, position, value)
                    result = run(corrupt)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(result.stdout, b"")
                    self.assertIn(b"token", result.stderr)

if __name__ == '__main__':
    unittest.main()
