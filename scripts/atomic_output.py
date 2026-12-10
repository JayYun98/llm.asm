"""Shared publication of generated binary artifacts."""
import contextlib
import os


@contextlib.contextmanager
def atomic_output(out_path: str):
    """Replace a destination only after a complete write to a sibling file."""
    tmp_path = f"{out_path}.tmp{os.getpid()}"
    out = open(tmp_path, "xb")
    try:
        with out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
