import os
import subprocess
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SMOKE_SCRIPT = REPOSITORY_ROOT / "scripts" / "run_smoke_test.sh"


class SmokeScriptContractTest(unittest.TestCase):
    def test_help_describes_temporary_workflow_and_success_marker(self) -> None:
        if os.name == "nt":
            resolved = SMOKE_SCRIPT.resolve()
            mount_root = "/" + "mnt" + "/"
            converted = (
                f"{mount_root}{resolved.drive[0].lower()}/"
                + resolved.as_posix().split(":/", 1)[1]
            )
            command = ["wsl.exe", "bash", converted, "--help"]
        else:
            command = ["bash", str(SMOKE_SCRIPT), "--help"]
        result = subprocess.run(
            command,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("temporary directory", result.stdout)
        self.assertIn("query before insertion", result.stdout)
        self.assertIn("CELL_DSG_SMOKE_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
