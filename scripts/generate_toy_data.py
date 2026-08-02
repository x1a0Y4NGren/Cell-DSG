#!/usr/bin/env python3
"""Generate deterministic binary vectors for build and smoke testing only."""

from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path


def positive_integer(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def write_vectors(
    path: Path,
    *,
    count: int,
    dimension: int,
    generator: random.Random,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(struct.pack("<II", count, dimension))
        for _ in range(count):
            row = [generator.uniform(-1.0, 1.0) for _ in range(dimension)]
            stream.write(struct.pack(f"<{dimension}f", *row))
    temporary.replace(path)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate small deterministic float32 vectors for Cell-DSG smoke "
            "testing. These vectors are not paper experiment data."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points", type=positive_integer, default=64)
    parser.add_argument("--queries", type=positive_integer, default=8)
    parser.add_argument("--dimension", type=positive_integer, default=16)
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    generator = random.Random(arguments.seed)
    data_path = arguments.output_dir / "data.bin"
    query_path = arguments.output_dir / "query.bin"
    write_vectors(
        data_path,
        count=arguments.points,
        dimension=arguments.dimension,
        generator=generator,
    )
    write_vectors(
        query_path,
        count=arguments.queries,
        dimension=arguments.dimension,
        generator=generator,
    )
    print(
        "Generated deterministic smoke-test vectors: "
        f"points={arguments.points}, queries={arguments.queries}, "
        f"dimension={arguments.dimension}, seed={arguments.seed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
