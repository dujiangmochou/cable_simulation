# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run cable tests with the unchanged Newton parallel test runner."""

import sys
from pathlib import Path

from newton.tests.thirdparty.unittest_parallel import main

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if not any(arg in ("-s", "--start-directory") or arg.startswith("--start-directory=") for arg in sys.argv[1:]):
        sys.argv.extend(["--start-directory", str(root), "--top-level-directory", str(root.parents[1])])
    main()
