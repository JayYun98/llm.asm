"""Independent .asmbin v3 row decoder for verification tools."""
import numpy as np


def row_size(k, code, scale_bytes):
    if code == 0 and k > 0 and k % 32 == 0 and scale_bytes in (2, 4):
        return k + (k // 32) * scale_bytes
    if code == 2 and k > 0 and k % 64 == 0 and scale_bytes == 2:
        return k // 2 + k // 16
    raise ValueError(f"invalid quant code/geometry: code={code}, K={k}, scales={scale_bytes} B")


def unpack_rows(raw, k, code, scale_bytes):
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, row_size(k, code, scale_bytes))
    if code == 2:
        packed = rows[:, :k // 2].reshape(-1, k // 64, 32)
        codes = np.empty((len(rows), k // 64, 64), dtype=np.int8)
        codes[:, :, :32] = (packed % 16).astype(np.int8) - 8
        codes[:, :, 32:] = (packed // 16).astype(np.int8) - 8
        body = k // 2
    else:
        codes = rows[:, :k].view(np.int8)
        body = k
    scales = rows[:, body:].view("<f2" if scale_bytes == 2 else "<f4")
    return codes.reshape(len(rows), k // 32, 32), scales
