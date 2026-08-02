#!/usr/bin/env python3

import argparse
import pathlib
import subprocess
import tempfile
import unittest


class DynamicSplitCliTest(unittest.TestCase):
    generator: pathlib.Path

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def paths(self) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        return (
            self.root / "initial.bin",
            self.root / "remaining.bin",
            self.root / "split.phase51.config",
        )

    def run_generator(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.generator), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def generation_args(
        self, *, n: str = "50", selector: tuple[str, str] = ("-initial_ratio", "0.58")
    ) -> list[str]:
        initial, remaining, sidecar = self.paths()
        return [
            "-N",
            n,
            "-seed",
            "2025",
            selector[0],
            selector[1],
            "-initial_labels_path",
            str(initial),
            "-remaining_labels_path",
            str(remaining),
            "-sidecar_path",
            str(sidecar),
        ]

    def generate_valid(self) -> subprocess.CompletedProcess[str]:
        completed = self.run_generator(*self.generation_args())
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed

    def verify(self) -> subprocess.CompletedProcess[str]:
        initial, remaining, sidecar = self.paths()
        return self.run_generator(
            "--verify",
            "-N",
            "50",
            "-seed",
            "2025",
            "-initial_labels_path",
            str(initial),
            "-remaining_labels_path",
            str(remaining),
            "-sidecar_path",
            str(sidecar),
        )

    def test_missing_required_flags_fail(self) -> None:
        completed = self.run_generator()
        self.assertNotEqual(completed.returncode, 0)

    def test_ratio_and_size_are_mutually_exclusive(self) -> None:
        args = self.generation_args() + ["-initial_size", "10"]
        completed = self.run_generator(*args)
        self.assertNotEqual(completed.returncode, 0)

    def test_ratio_must_be_finite_and_in_open_interval(self) -> None:
        for ratio in ("nan", "inf", "-inf", "0", "1", "-0.5", "1.5"):
            with self.subTest(ratio=ratio):
                completed = self.run_generator(
                    *self.generation_args(selector=("-initial_ratio", ratio))
                )
                self.assertNotEqual(completed.returncode, 0)

    def test_initial_size_must_leave_both_sets_nonempty(self) -> None:
        for size in ("0", "50", "51"):
            with self.subTest(size=size):
                completed = self.run_generator(
                    *self.generation_args(selector=("-initial_size", size))
                )
                self.assertNotEqual(completed.returncode, 0)

    def test_n_must_fit_uint32_labels(self) -> None:
        completed = self.run_generator(
            *self.generation_args(n="4294967296", selector=("-initial_size", "1"))
        )
        self.assertNotEqual(completed.returncode, 0)

    def test_output_paths_must_be_distinct(self) -> None:
        args = self.generation_args()
        initial = args[args.index("-initial_labels_path") + 1]
        args[args.index("-remaining_labels_path") + 1] = initial
        completed = self.run_generator(*args)
        self.assertNotEqual(completed.returncode, 0)

    def test_generation_uses_cpp_double_floor_and_verify_is_read_only(self) -> None:
        completed = self.generate_valid()
        self.assertIn("[DynamicSplit][Generate]", completed.stdout)
        self.assertIn("N=50", completed.stdout)
        self.assertIn("InitialCount=28", completed.stdout)
        self.assertIn("RemainingCount=22", completed.stdout)
        before = [path.read_bytes() for path in self.paths()]
        verified = self.verify()
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertNotIn("[DynamicSplit][Generate]", verified.stdout)
        self.assertEqual(before, [path.read_bytes() for path in self.paths()])

    def test_verify_rejects_payload_mutation(self) -> None:
        self.generate_valid()
        initial, _, _ = self.paths()
        payload = bytearray(initial.read_bytes())
        payload[-1] ^= 1
        initial.write_bytes(payload)
        completed = self.verify()
        self.assertNotEqual(completed.returncode, 0)

    def test_verify_rejects_sidecar_mutation(self) -> None:
        self.generate_valid()
        _, _, sidecar = self.paths()
        sidecar.write_text(sidecar.read_text(encoding="utf-8") + "unknown=value\n", encoding="utf-8")
        completed = self.verify()
        self.assertNotEqual(completed.returncode, 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", required=True, type=pathlib.Path)
    args, unittest_args = parser.parse_known_args()
    DynamicSplitCliTest.generator = args.generator
    unittest.main(argv=[__file__, *unittest_args])


if __name__ == "__main__":
    main()
