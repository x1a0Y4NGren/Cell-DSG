import hashlib
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPOSITORY_ROOT / "scripts" / "generate_toy_data.py"


def read_vectors(path: Path) -> tuple[int, int, bytes]:
    payload = path.read_bytes()
    count, dimension = struct.unpack_from("<II", payload)
    expected_size = 8 + count * dimension * 4
    if len(payload) != expected_size:
        raise AssertionError(
            f"{path} has {len(payload)} bytes; expected {expected_size}"
        )
    return count, dimension, payload[8:]


class GenerateToyDataTest(unittest.TestCase):
    def run_generator(self, output: Path) -> None:
        subprocess.run(
            [
                sys.executable,
                str(GENERATOR),
                "--output-dir",
                str(output),
                "--points",
                "64",
                "--queries",
                "8",
                "--dimension",
                "16",
                "--seed",
                "2025",
            ],
            check=True,
            text=True,
            capture_output=True,
        )

    def test_generates_deterministic_binary_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as first_text, tempfile.TemporaryDirectory() as second_text:
            first = Path(first_text)
            second = Path(second_text)
            self.run_generator(first)
            self.run_generator(second)

            point_count, point_dim, point_payload = read_vectors(first / "data.bin")
            query_count, query_dim, query_payload = read_vectors(first / "query.bin")
            self.assertEqual((point_count, point_dim), (64, 16))
            self.assertEqual((query_count, query_dim), (8, 16))
            self.assertNotEqual(point_payload[: 16 * 4], query_payload[: 16 * 4])
            self.assertEqual(
                hashlib.sha256((first / "data.bin").read_bytes()).digest(),
                hashlib.sha256((second / "data.bin").read_bytes()).digest(),
            )
            self.assertEqual(
                hashlib.sha256((first / "query.bin").read_bytes()).digest(),
                hashlib.sha256((second / "query.bin").read_bytes()).digest(),
            )

    def test_rejects_nonpositive_shape(self) -> None:
        with tempfile.TemporaryDirectory() as output_text:
            result = subprocess.run(
                [
                    sys.executable,
                    str(GENERATOR),
                    "--output-dir",
                    output_text,
                    "--points",
                    "0",
                ],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("positive integer", result.stderr)


if __name__ == "__main__":
    unittest.main()
