#!/usr/bin/env python3

import argparse
import os
import random
import struct
import tempfile
from pathlib import Path


ATTR_MAGIC = 0x41545452
ATTR_VERSION = 1
INT32_MAX = (1 << 31) - 1
UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1


def generate_rows(n: int, attr_dim: int, seed: int, value_max: int):
    rng = random.Random(seed)
    for label in range(n):
        yield (label, *(rng.randint(0, value_max) for _ in range(attr_dim - 1)))


def write_attributes(path: Path, n: int, attr_dim: int, seed: int, value_max: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as out:
            descriptor = -1
            out.write(struct.pack("<IIQI", ATTR_MAGIC, ATTR_VERSION, n, attr_dim))
            for row in generate_rows(n, attr_dim, seed, value_max):
                out.write(struct.pack(f"<{attr_dim}i", *row))
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if descriptor != -1:
            os.close(descriptor)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def validate_numeric_inputs(n: int, attr_dim: int, seed: int, value_max: int) -> None:
    if not 1 <= n <= INT32_MAX + 1:
        raise ValueError(f"N must be in [1, {INT32_MAX + 1}]")
    if not 1 <= attr_dim <= UINT32_MAX:
        raise ValueError(f"attr-dim must be in [1, {UINT32_MAX}]")
    if not 0 <= seed <= UINT64_MAX:
        raise ValueError(f"seed must be in [0, {UINT64_MAX}]")
    if not 0 <= value_max <= INT32_MAX:
        raise ValueError(f"value-max must be in [0, {INT32_MAX}]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic ATTR v1 attributes")
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--attr-dim", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--value-max", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        validate_numeric_inputs(args.N, args.attr_dim, args.seed, args.value_max)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    write_attributes(args.output, args.N, args.attr_dim, args.seed, args.value_max)


if __name__ == "__main__":
    main()
