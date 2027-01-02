"""Unpacks the answers next to the packed files, where the programs look for them.

    python src/unpack.py
"""
import gzip
import pathlib

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
for folder in ("crossing", "paid"):
    for packed in sorted((DATA / folder).glob("*.jsonl.gz")):
        if "_seen" not in packed.name:  # these stay packed
            packed.with_suffix("").write_bytes(gzip.decompress(packed.read_bytes()))
            print("unpacked", packed.with_suffix("").name)
