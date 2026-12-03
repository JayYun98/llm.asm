import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("merge_safetensors.py")


def make_shard(path, name, data):
    header = json.dumps({name: {"dtype": "U8", "shape": [len(data)],
                                "data_offsets": [0, len(data)]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


class MergeSafetensorsTests(unittest.TestCase):
    def test_rejects_output_aliases_without_changing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "shard.safetensors"
            make_shard(shard, "x", b"abc")
            original = shard.read_bytes()
            symlink = Path(tmp) / "symlink"
            symlink.symlink_to(shard)
            hardlink = Path(tmp) / "hardlink"
            os.link(shard, hardlink)
            for output in (shard, symlink, hardlink):
                with self.subTest(output=output):
                    result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("output must not be an input shard", result.stderr)
                    self.assertEqual(shard.read_bytes(), original)

    def test_merges_distinct_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, output = (Path(tmp) / name for name in ("a", "b", "out"))
            make_shard(first, "x", b"abc")
            make_shard(second, "y", b"de")
            subprocess.run([sys.executable, SCRIPT, output, first, second], check=True,
                           capture_output=True)
            merged = output.read_bytes()
            length = struct.unpack("<Q", merged[:8])[0]
            header = json.loads(merged[8:8 + length])
            self.assertEqual(header["x"]["data_offsets"], [0, 3])
            self.assertEqual(header["y"]["data_offsets"], [3, 5])
            self.assertEqual(merged[8 + length:], b"abcde")

    def test_truncated_shard_leaves_output_unchanged(self):
        for previous in (None, b"previous output"):
            with self.subTest(replace=previous is not None), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                shard, output = directory / "shard", directory / "out"
                make_shard(shard, "x", b"abc")
                complete_shard = shard.read_bytes()
                shard.write_bytes(complete_shard[:-1])
                if previous is not None:
                    output.write_bytes(previous)
                    output.chmod(0o640)
                expected_mode = (output if previous is not None else shard).stat().st_mode & 0o777
                entries = set(directory.iterdir())

                command = [sys.executable, SCRIPT, output, shard]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("truncated shard:", result.stderr)
                self.assertEqual(output.read_bytes() if output.exists() else None, previous)
                self.assertEqual(set(directory.iterdir()), entries)

                shard.write_bytes(complete_shard)
                subprocess.run(command, check=True, capture_output=True)
                merged = output.read_bytes()
                length = struct.unpack("<Q", merged[:8])[0]
                self.assertEqual(json.loads(merged[8:8 + length]),
                                 {"x": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}})
                self.assertEqual(merged[8 + length:], b"abc")
                self.assertEqual(output.stat().st_mode & 0o777, expected_mode)

    def test_replaces_distinct_output_through_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, target, output = (Path(tmp) / name for name in ("shard", "target", "out"))
            make_shard(shard, "x", b"abc")
            target.write_bytes(b"previous output")
            output.symlink_to(target.name)

            subprocess.run([sys.executable, SCRIPT, output, shard], check=True,
                           capture_output=True)

            self.assertEqual(os.readlink(output), target.name)
            self.assertEqual(target.read_bytes(), shard.read_bytes())

    def test_rejects_output_symlink_through_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, target, output = (Path(tmp) / name for name in ("shard", "target", "out"))
            make_shard(shard, "x", b"abc")
            target.write_bytes(b"previous output")
            link = Path("missing") / ".." / target.name
            output.symlink_to(link)

            result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                    capture_output=True, text=True)

            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(os.readlink(output), str(link))
            self.assertEqual(target.read_bytes(), b"previous output")

    def test_rejects_fifo_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, fifo = (Path(tmp) / name for name in ("shard", "fifo"))
            make_shard(shard, "x", b"abc")
            os.mkfifo(fifo)

            result = subprocess.run([sys.executable, SCRIPT, fifo, shard],
                                    capture_output=True, text=True, timeout=5)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output must be a regular file", result.stderr)
            self.assertTrue(stat.S_ISFIFO(fifo.stat().st_mode))


if __name__ == "__main__":
    unittest.main()
