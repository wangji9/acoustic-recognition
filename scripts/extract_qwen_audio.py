"""Extract Qwen2.5-Omni-3B's published audio tower from its first weight shard."""

import argparse
import json
from pathlib import Path
from struct import pack, unpack


def extract(source, output):
    prefix = "thinker.audio_tower."
    with source.open("rb") as incoming:
        size = unpack("<Q", incoming.read(8))[0]
        tensors = json.loads(incoming.read(size))
        audio = {key.removeprefix(prefix): value for key, value in tensors.items() if key.startswith(prefix)}
        ordered = sorted(audio.values(), key=lambda value: value["data_offsets"][0])
        start = ordered[0]["data_offsets"][0]
        end = ordered[-1]["data_offsets"][1]
        if sum(item["data_offsets"][1] - item["data_offsets"][0] for item in ordered) != end - start:
            raise ValueError("Expected contiguous audio weights in the Qwen2.5-Omni-3B shard")
        if source.stat().st_size < 8 + size + end:
            raise ValueError("The audio weight bytes have not finished downloading")
        for tensor in ordered:
            tensor["data_offsets"] = [offset - start for offset in tensor["data_offsets"]]
        header = json.dumps(audio, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        incoming.seek(8 + size + start)
        with output.open("wb") as target:
            target.write(pack("<Q", len(header)))
            target.write(header)
            remaining = end - start
            while remaining:
                chunk = incoming.read(min(remaining, 16 * 1024 * 1024))
                target.write(chunk)
                remaining -= len(chunk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.source, args.output)
