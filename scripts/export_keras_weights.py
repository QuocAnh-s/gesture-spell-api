"""Extract trained float32 weights from Keras 3 (.keras) archive to lightweight NumPy .npz.

Allows zero-TensorFlow CPU inference (< 5 ms) for the 3-layer Quick, Draw! gesture CNN
while verifying the exact SHA-256 checksum against models/metadata.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

EXPECTED_LAYERS = {
    "/layers/conv2d/vars/0": "conv1_w",
    "/layers/conv2d/vars/1": "conv1_b",
    "/layers/conv2d_1/vars/0": "conv2_w",
    "/layers/conv2d_1/vars/1": "conv2_b",
    "/layers/conv2d_2/vars/0": "conv3_w",
    "/layers/conv2d_2/vars/1": "conv3_b",
    "/layers/dense/vars/0": "dense1_w",
    "/layers/dense/vars/1": "dense1_b",
    "/layers/dense_1/vars/0": "dense2_w",
    "/layers/dense_1/vars/1": "dense2_b",
}


def extract_hdf5_v0_tensors(h5_bytes: bytes) -> dict[str, np.ndarray]:
    """Read uncompressed contiguous float32 datasets from an HDF5 v0 weights buffer."""
    if not h5_bytes.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError("Invalid HDF5 magic header.")

    def u16(offset: int) -> int:
        return int(struct.unpack_from("<H", h5_bytes, offset)[0])

    def u32(offset: int) -> int:
        return int(struct.unpack_from("<I", h5_bytes, offset)[0])

    def u64(offset: int) -> int:
        return int(struct.unpack_from("<Q", h5_bytes, offset)[0])

    def read_cstr(offset: int) -> str:
        end = h5_bytes.index(0, offset)
        return h5_bytes[offset:end].decode("utf-8")

    def read_v1_header(offset: int) -> list[tuple[int, bytes]]:
        if h5_bytes[offset] != 1:
            raise ValueError(f"Expected HDF5 v1 object header at offset {offset}.")
        hdr_size = u32(offset + 8)
        msgs: list[tuple[int, bytes]] = []

        def parse_block(pos: int, end: int) -> None:
            while pos + 8 <= end:
                mtype = u16(pos)
                msize = u16(pos + 2)
                mdata = h5_bytes[pos + 8 : pos + 8 + msize]
                if mtype == 0x0010:  # Object Header Continuation
                    cont_off, cont_len = struct.unpack_from("<QQ", mdata, 0)
                    parse_block(cont_off, cont_off + cont_len)
                elif mtype != 0x0000:
                    msgs.append((mtype, mdata))
                pos += 8 + msize

        parse_block(offset + 16, offset + 16 + hdr_size)
        return msgs

    datasets: dict[str, np.ndarray] = {}

    def walk(hdr_off: int, prefix: str = "") -> None:
        msgs = read_v1_header(hdr_off)
        sym = [d for t, d in msgs if t == 0x0011]
        if sym:
            btree_off, heap_off = struct.unpack_from("<QQ", sym[0], 0)
            heap_data = u64(heap_off + 24)

            def walk_btree(boff: int) -> None:
                if h5_bytes[boff : boff + 4] != b"TREE":
                    raise ValueError(f"Expected B-tree node at {boff}")
                level = h5_bytes[boff + 5]
                used = u16(boff + 6)
                pos = boff + 24
                for _ in range(used):
                    child = u64(pos + 8)
                    pos += 16
                    if level == 0:
                        if h5_bytes[child : child + 4] != b"SNOD":
                            raise ValueError(f"Expected SNOD node at {child}")
                        nsym = u16(child + 6)
                        sp = child + 8
                        for _ in range(nsym):
                            name_off = u64(sp)
                            obj_off = u64(sp + 8)
                            sp += 40
                            name = read_cstr(heap_data + name_off)
                            walk(obj_off, f"{prefix}/{name}")
                    else:
                        walk_btree(child)

            walk_btree(btree_off)
            return

        ds = [d for t, d in msgs if t == 0x0001]
        dl = [d for t, d in msgs if t == 0x0008]
        if ds and dl:
            ndim = ds[0][1]
            shape = struct.unpack_from(f"<{ndim}Q", ds[0], 8)
            dl_ver, dl_cls = dl[0][0], dl[0][1]
            if dl_ver != 3 or dl_cls != 1:
                raise ValueError(f"Unsupported HDF5 layout version={dl_ver}, class={dl_cls}")
            data_off, data_sz = struct.unpack_from("<QQ", dl[0], 2)
            arr = np.frombuffer(h5_bytes, dtype="<f4", count=data_sz // 4, offset=data_off).copy()
            datasets[prefix] = arr.reshape(shape)

    root_obj_hdr = u64(56 + 8)
    walk(root_obj_hdr)
    return datasets


def export_keras_to_npz(keras_path: Path, output_path: Path, metadata_path: Path | None) -> int:
    """Verify SHA-256 (if metadata provided), extract all CNN tensors, and save compressed .npz."""
    raw_keras = keras_path.read_bytes()
    actual_sha = hashlib.sha256(raw_keras).hexdigest()

    if metadata_path and metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("modelSha256")
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    with zipfile.ZipFile(keras_path, "r") as zf:
        h5_bytes = zf.read("model.weights.h5")

    raw_tensors = extract_hdf5_v0_tensors(h5_bytes)
    exported: dict[str, np.ndarray] = {}
    for h5_key, clean_name in EXPECTED_LAYERS.items():
        if h5_key not in raw_tensors:
            raise KeyError(f"Missing expected layer weight in HDF5: {h5_key}")
        exported[clean_name] = raw_tensors[h5_key]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **exported)
    return sum(arr.size for arr in exported.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export gesture.keras CNN weights to .npz.")
    parser.add_argument("--keras", default="models/gesture.keras", help="Path to gesture.keras")
    parser.add_argument("--metadata", default="models/metadata.json", help="Path to metadata.json")
    parser.add_argument(
        "--output", default="models/gesture_cnn_weights.npz", help="Output .npz path"
    )
    args = parser.parse_args()

    total_params = export_keras_to_npz(
        keras_path=Path(args.keras),
        output_path=Path(args.output),
        metadata_path=Path(args.metadata) if args.metadata else None,
    )
    size_kb = Path(args.output).stat().st_size / 1024.0
    print(f"Exported {total_params:,} float32 parameters -> {args.output} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
