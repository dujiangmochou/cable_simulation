# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify that importing the extension leaves the Newton implementation separate."""

import subprocess
import sys
import unittest


class TestPackageBoundary(unittest.TestCase):
    def test_upstream_isolation(self):
        """Keep original solver and Warp adjoint identities after loading cable extensions."""
        code = """
from newton.solvers import SolverVBD, SolverFeatherstone
from newton._src.solvers.featherstone.kernels import dense_gemm
old_gradient, old_replay = dense_gemm.custom_grad_func, dense_gemm.custom_replay_func
from cable_sim.solvers import SolverVBD as CableVBD, SolverFeatherstone as CableFeatherstone
from cable_sim.solvers.featherstone.kernels import dense_gemm as cable_gemm
from newton.solvers import SolverVBD as original_vbd, SolverFeatherstone as original_featherstone
assert original_vbd is SolverVBD
assert original_featherstone is SolverFeatherstone
assert not hasattr(SolverVBD, 'CosseratGradientMode')
assert issubclass(CableVBD, SolverVBD) and CableVBD is not SolverVBD
assert issubclass(CableFeatherstone, SolverFeatherstone) and CableFeatherstone is not SolverFeatherstone
assert CableVBD._init_joint_constraint_layout is SolverVBD._init_joint_constraint_layout
assert cable_gemm is not dense_gemm
assert dense_gemm.custom_grad_func is old_gradient
assert dense_gemm.custom_replay_func is old_replay
assert cable_gemm.custom_grad_func is not None
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
