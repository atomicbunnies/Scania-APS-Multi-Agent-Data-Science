"""Exercise raw access controls without referring to any benchmark file."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DevelopmentGuardTests(unittest.TestCase):
    def test_allows_one_input_and_denies_other_reads_and_writes(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "approved.csv").write_text("approved", encoding="utf-8")
            (directory / "blocked.csv").write_text("blocked", encoding="utf-8")
            program = """
import os
import sys
from pathlib import Path
from src.guard import RawInputGuard

folder = Path(sys.argv[1])
guard = RawInputGuard(folder, 'approved.csv')
sys.addaudithook(guard)
assert (folder / 'approved.csv').read_text() == 'approved'
for name, flags in [('blocked.csv', os.O_RDONLY), ('approved.csv', os.O_WRONLY)]:
    try:
        descriptor = os.open(folder / name, flags)
    except PermissionError:
        print(f'denied {name}: {flags}')
    else:
        os.close(descriptor)
        raise AssertionError(f'unexpected raw access: {name}')
assert guard.observed == {'approved.csv'}
assert guard.denied == {'approved.csv', 'blocked.csv'}
"""
            result = subprocess.run(
                [sys.executable, "-c", program, os.fspath(directory)],
                check=True, text=True, capture_output=True
            )
            self.assertIn("denied blocked.csv", result.stdout)
            self.assertIn("denied approved.csv", result.stdout)


if __name__ == "__main__":
    unittest.main()
