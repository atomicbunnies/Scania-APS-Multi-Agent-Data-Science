"""Audit raw-input access inside the development Python process."""

import os
import runpy
import sys
from pathlib import Path

from src.common import ARTIFACTS, ROOT, write_json

TRAINING_NAME = "aps_failure_training_set.csv"
DEVELOPMENT_STAGES = {
    "src.data": "data",
    "src.modeling": "modeling",
    "src.verify_development": "review",
}


class RawInputGuard:
    def __init__(self, raw_root, approved_name):
        self.raw_root = Path(raw_root).resolve()
        self.approved = self.raw_root / approved_name
        self.observed = set()
        self.denied = set()

    def __call__(self, event, args):
        if event != "open":
            return
        target, mode, flags = args
        if isinstance(target, int):
            return
        try:
            lexical = Path(os.path.abspath(os.fsdecode(target)))
            physical = lexical.resolve()
        except (TypeError, ValueError, OSError, RuntimeError):
            return
        if lexical.is_relative_to(self.raw_root):
            path = lexical
        elif physical.is_relative_to(self.raw_root):
            path = physical
        else:
            return
        writes = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if path != self.approved or physical != self.approved or writes:
            self.denied.add(path.relative_to(self.raw_root).as_posix())
            raise PermissionError("raw input denied by the development audit hook")
        self.observed.add(path.relative_to(self.raw_root).as_posix())


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in DEVELOPMENT_STAGES:
        raise SystemExit("usage: python -m src.guard {src.data|src.modeling|src.verify_development}")
    module = sys.argv[1]
    guard = RawInputGuard(ROOT / "data" / "raw", TRAINING_NAME)
    sys.addaudithook(guard)
    status = "failed"
    try:
        runpy.run_module(module, run_name="__main__")
        if guard.observed != {TRAINING_NAME} or guard.denied:
            raise RuntimeError("unexpected raw input access")
        status = "passed"
    finally:
        write_json(ARTIFACTS / "evidence" / f"access-{DEVELOPMENT_STAGES[module]}.json", {
            "stage": module,
            "status": status,
            "opened_read_only": sorted(guard.observed),
            "denied": sorted(guard.denied),
            "scope": "Python open audit events within this process"
        })


if __name__ == "__main__":
    main()
