# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run project examples with ``python -m cable_sim.examples <name>``."""

import runpy
import sys
from pathlib import Path


def main() -> None:
    """Discover project examples and forward command-line options to one module."""
    root = Path(__file__).parent
    examples = {
        path.stem.removeprefix("example_"): "cable_sim.examples."
        + ".".join(path.relative_to(root).with_suffix("").parts)
        for path in sorted(root.rglob("example_*.py"))
    }
    name = sys.argv[1] if len(sys.argv) > 1 else "cosserat_cable_drop"
    if name in ("-h", "--help", "--list"):
        print("Usage: python -m cable_sim.examples <name> [options]")
        print("Available examples:")
        for example in examples:
            print(f"  {example}")
        return
    if name not in examples:
        raise SystemExit(f"Unknown cable example {name!r}. Use --list to see available examples.")
    module = examples[name]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
