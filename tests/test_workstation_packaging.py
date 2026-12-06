"""Cross-platform release regressions independent of the historical data."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from quant_patchtst.workstation.backend import writer_lock


class ProcessOwnershipTests(unittest.TestCase):
    def test_writer_lock_survives_contention_and_can_be_reacquired(self):
        with tempfile.TemporaryDirectory(prefix="quant lock ") as tmp:
            path = Path(tmp) / "writer.lock"
            cmd = [
                sys.executable, "-c",
                "from pathlib import Path\n"
                "import sys\n"
                "from quant_patchtst.workstation.backend import writer_lock\n"
                "try: lock = writer_lock(Path(sys.argv[1]))\n"
                "except OSError: sys.exit(3)\n"
                "lock.close()\n", str(path),
            ]
            with writer_lock(path):
                self.assertEqual(subprocess.run(cmd).returncode, 3)
            self.assertEqual(subprocess.run(cmd).returncode, 0)


if __name__ == "__main__":
    unittest.main()
