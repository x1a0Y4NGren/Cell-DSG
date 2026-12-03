#!/usr/bin/env python3

import argparse
import bisect
import hashlib
import json
import math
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


def finite_zipf_pmf(domain_size: int, theta: float) -> list[float]:
    if domain_size <= 0:
        raise ValueError("finite Zipf domain must be positive")
    if not math.isfinite(theta) or theta < 0.0:
        raise ValueError("finite Zipf exponent must be finite and non-negative")
    weights = [(rank + 1) ** (-theta) for rank in range(domain_size)]
    normalizer = math.fsum(weights)
    probabilities = [weight / normalizer for weight in weights]
    probabilities[-1] += 1.0 - math.fsum(probabilities)
    return probabilities


def derive_stream_seed(seed: int, attribute_index: int) -> int:
    material = f"cell-dsg-attribute-v1:{seed}:{attribute_index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(material).digest(), "big")


def generate_zipf_rows(
    n: int, attr_dim: int, seed: int, value_max: int, alpha: float
):
    probabilities = finite_zipf_pmf(value_max + 1, alpha)
    cumulative = []
    running = 0.0
    for probability in probabilities:
        running += probability
        cumulative.append(running)
    cumulative[-1] = 1.0
    streams = [
        random.Random(derive_stream_seed(seed, attribute_index))
        for attribute_index in range(1, attr_dim)
    ]
    for label in range(n):
        yield (
            label,
            *(
                min(bisect.bisect_left(cumulative, stream.random()), value_max)
                for stream in streams
            ),
        )


def quantile(values: list[int], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


class AttributeStatistics:
    def __init__(self, attr_dim: int):
        self.values = [[] for _ in range(attr_dim)]
        self.sums = [0 for _ in range(attr_dim)]
        self.sum_products = [[0 for _ in range(attr_dim)] for _ in range(attr_dim)]

    def add(self, row: tuple[int, ...]) -> None:
        for index, value in enumerate(row):
            self.values[index].append(value)
            self.sums[index] += value
        for first, first_value in enumerate(row):
            for second in range(first, len(row)):
                product = first_value * row[second]
                self.sum_products[first][second] += product
                if first != second:
                    self.sum_products[second][first] += product

    def manifest(self) -> tuple[list[dict[str, object]], list[list[float]]]:
        count = len(self.values[0])
        attributes = []
        for values in self.values:
            attributes.append(
                {
                    "distinct": len(set(values)),
                    "max": max(values),
                    "mean": self._rounded(sum(values) / count),
                    "min": min(values),
                    "quantiles": {
                        "p0": quantile(values, 0.0),
                        "p25": quantile(values, 0.25),
                        "p50": quantile(values, 0.5),
                        "p75": quantile(values, 0.75),
                        "p100": quantile(values, 1.0),
                    },
                }
            )
        correlations = []
        for first in range(len(self.values)):
            row = []
            first_variance = count * self.sum_products[first][first] - self.sums[first] ** 2
            for second in range(len(self.values)):
                second_variance = (
                    count * self.sum_products[second][second] - self.sums[second] ** 2
                )
                denominator = math.sqrt(first_variance * second_variance)
                numerator = (
                    count * self.sum_products[first][second]
                    - self.sums[first] * self.sums[second]
                )
                correlation = numerator / denominator if denominator else 0.0
                if first == second and first_variance:
                    correlation = 1.0
                row.append(self._rounded(correlation))
            correlations.append(row)
        return attributes, correlations

    @staticmethod
    def _rounded(value: float) -> float:
        return round(value, 12)


def write_attributes(
    path: Path,
    n: int,
    attr_dim: int,
    seed: int,
    value_max: int,
    statistics: AttributeStatistics | None = None,
    distribution: str = "uniform",
    zipf_alpha: float | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as out:
            descriptor = -1
            out.write(struct.pack("<IIQI", ATTR_MAGIC, ATTR_VERSION, n, attr_dim))
            rows = (
                generate_rows(n, attr_dim, seed, value_max)
                if distribution == "uniform"
                else generate_zipf_rows(n, attr_dim, seed, value_max, zipf_alpha)
            )
            for row in rows:
                out.write(struct.pack(f"<{attr_dim}i", *row))
                if statistics is not None:
                    statistics.add(row)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if descriptor != -1:
            os.close(descriptor)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_manifest(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as out:
            descriptor = -1
            json.dump(document, out, indent=2, sort_keys=True)
            out.write("\n")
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
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--distribution", choices=("uniform", "zipf"), default="uniform"
    )
    parser.add_argument("--zipf-alpha", type=float)
    parser.add_argument("--zipf-theta", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        validate_numeric_inputs(args.N, args.attr_dim, args.seed, args.value_max)
        if args.zipf_alpha is not None and args.zipf_theta is not None:
            raise ValueError("zipf-alpha and zipf-theta are mutually exclusive")
        exponent = (
            args.zipf_theta if args.zipf_theta is not None else args.zipf_alpha
        )
        exponent_name = "zipf-theta" if args.zipf_theta is not None else "zipf-alpha"
        if args.distribution == "zipf":
            if exponent is None:
                raise ValueError("zipf distribution requires zipf-theta or zipf-alpha")
            try:
                finite_zipf_pmf(args.value_max + 1, exponent)
            except ValueError as error:
                raise ValueError(
                    f"{exponent_name} must be finite and non-negative"
                ) from error
        elif exponent is not None:
            raise ValueError(
                "zipf-alpha/zipf-theta are only valid with distribution=zipf"
            )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if args.manifest is not None and args.manifest.resolve() == args.output.resolve():
        raise SystemExit("manifest and output must be different paths")
    statistics = AttributeStatistics(args.attr_dim) if args.manifest is not None else None
    write_attributes(
        args.output,
        args.N,
        args.attr_dim,
        args.seed,
        args.value_max,
        statistics,
        args.distribution,
        exponent,
    )
    if args.manifest is not None:
        attributes, correlations = statistics.manifest()
        artifact = args.output.read_bytes()
        write_manifest(
            args.manifest,
            {
                "artifact": {
                    "bytes": len(artifact),
                    "sha256": hashlib.sha256(artifact).hexdigest(),
                },
                "attributes": attributes,
                "correlation": correlations,
                "format_version": 1,
                "generator": {
                    "N": args.N,
                    "attr_dim": args.attr_dim,
                    "seed": args.seed,
                    "value_max": args.value_max,
                    **(
                        {}
                        if args.distribution == "uniform"
                        else {
                            "distribution": "zipf",
                            **(
                                {"zipf_theta": exponent}
                                if args.zipf_theta is not None
                                else {"zipf_alpha": exponent}
                            ),
                            "stream_derivation": "sha256(seed, attribute_index)",
                            "pmf": "P(x=r)=(r+1)^(-theta)/sum(k+1)^(-theta)",
                        }
                    ),
                },
            },
        )


if __name__ == "__main__":
    main()
